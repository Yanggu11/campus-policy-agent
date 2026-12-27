"""查询改写：检索前先把问题改成更容易搜到答案的说法。

为什么需要（实测见学习库 踩坑与决策 2026-12-07）：
- 一个中文词对应好几个英法近义词，选错了就搜不到。文档里"补考"只写作 rattrapage / seconde session，
  英文 make-up exam 一次都没出现；用它做向量检索，补考条款掉到第 134 名，BM25 直接为零。
- 问题里多出来的词会抢权重："补考怎么申请"被各种"申请流程"带偏，补考条款排第 20。

做法：
1. 大模型改写：每道题都调。问了几件事就拆成几条查询（最多 3 条），每条一种法语、一种英语说法；
   问题里的具体对象（宿舍名、平台名、设备）保留
2. 术语表（glossary.json，词都在文档里出现过）：只把命中的条目交给大模型当提示，让它用文档里的词；
   一条都没命中时附上整张表，让它自己对应英文、法文或换了说法的问题（make-up exam → rattrapage）
3. 大模型不可用或失败时，退回术语表关键词（命中的话），再不行只用原句
4. 原句一定保留：每种说法分别检索，最后 RRF 合并，改写跑偏了也有原句兜底

为什么改成每题都调大模型（50 题对比，2026-12-10，学习库 实验记录 E14）：
- 原来术语表命中就只用表里的关键词。问题短的时候没问题，问题里有别的内容时就丢了：
  "Léonard de Vinci 宿舍有除颤器吗"只剩 logement résidence CROUS，除颤器那条掉出前 20。
  丢分的 6 题全是这种情况，改写后 Hit@6 0.80，比不改写（0.84）还低
- 新做法 Hit@6 0.89 / 0.91 / 0.91（三次改写，大模型不稳定），两件事的问题拆开后两边证据都能进前 6
- 早先 13 题消融里大模型反而更差（决策 004），原因是旧提示把整句翻成长句；
  新提示要求只留核心概念、按子问题拆开
- 代价：每题多一次大模型调用（实测中位 1.4 秒，最慢 2.1 秒）
"""
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
import threading
from typing import NamedTuple

from app.llm import LLMError, chat_json, has_key

GLOSSARY = json.loads((Path(__file__).parent / "glossary.json").read_text(encoding="utf-8"))

PROMPT = """你是检索助手。把学生的问题改写成用于检索法国大学（Centrale Lille）规章制度的查询。
要求：
- 输出 JSON：{{"queries": [{{"fr": "法语检索查询", "en": "英语检索查询"}}, ...]}}
- 问题只问一件事时，queries 只有 1 项；问题同时问了几件不同的事（比如"A 是什么？B 怎么办？"），每件事各写 1 项，最多 3 项
- 每项只保留那件事的核心概念，去掉"怎么、如何、请问"这类词；不要回答问题
- 问题里的具体对象（地名、宿舍名、平台名、设备、数字等）要保留，它们是区分答案的关键
- 专有名词（CVEC、VLS-TS、A+ 等）原样保留；不要加学校名（每份文档都有，加了没有区分度）
- 如果问题涉及下面术语表里的概念，改写时使用表里的法语、英语用词（这些是文档里实际使用的词）
术语表：
{glossary}
问题：{query}"""

MAX_SUBQUERIES = 3
REWRITE_MAX_TOKENS = 600


@dataclass
class Rewrite:
    original: str
    variants: list[str] = field(default_factory=list)   # 不含原句
    source: str = "none"                                  # none / glossary / llm / none(llm 失败)

    @property
    def queries(self) -> list[str]:
        return [self.original] + self.variants


def matched_entries(query: str) -> list[dict]:
    """问题命中的术语表条目。一个说法被另一个更长的说法包含时不算（"双学位"里的"学位"不算"毕业与学位"）。"""
    q = query.lower()
    spans = []                                            # (起点, 终点, 条目序号)
    for i, e in enumerate(GLOSSARY):
        for z in e["zh"]:
            start = q.find(z)
            while start != -1:
                spans.append((start, start + len(z), i))
                start = q.find(z, start + 1)
    kept = {i for s, t, i in spans
            if not any(s2 <= s and t <= t2 and t2 - s2 > t - s for s2, t2, _ in spans)}
    return [GLOSSARY[i] for i in sorted(kept)]


def glossary_variants(query: str) -> list[str]:
    """命中术语表时，生成一条法语、一条英语关键词查询（只用文档里出现过的词）。大模型不可用时的退路。"""
    entries = matched_entries(query)
    if not entries:
        return []
    fr = " ".join(t for e in entries for t in e["fr"])
    en = " ".join(t for e in entries for t in e["en"])
    return [fr, en]


def glossary_hint(query: str) -> str:
    """给大模型的术语提示：命中的条目；一条都没命中时给整张表（只含术语，不含文档原文）。"""
    entries = matched_entries(query) or GLOSSARY
    return "\n".join(f"- {e['concept']}：法语 {', '.join(e['fr'])}；英语 {', '.join(e['en'])}" for e in entries)


def rewrite_prompt(query: str) -> str:
    return PROMPT.format(glossary=glossary_hint(query), query=query)


def rewrite_profile() -> tuple[str, dict]:
    """改写结果取决于什么：环节配置（供应商、地址、模型、思考模式）、提示词模板、术语表、子查询上限、max_tokens。
    评测的改写缓存按这个分开存（evals/common.py），换模型或改提示词时不会误用别的配置的改写。"""
    from app.llm import role_config
    meta = role_config("rewrite").public() | {
        "prompt": hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()[:10],
        "glossary": hashlib.sha256(json.dumps(GLOSSARY, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:10],
        "max_subqueries": MAX_SUBQUERIES, "max_tokens": REWRITE_MAX_TOKENS}
    key = hashlib.sha256(json.dumps(meta, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    return f"{meta['provider']}-{meta['model']}-{meta['thinking']}-{key}", meta


def check_rewrite(data: dict) -> str | None:
    """改写的必要字段：queries 是列表，且至少一项有非空的法语或英语查询。{} 或 {"queries": []} 都算无效。"""
    items = data.get("queries")
    if not isinstance(items, list):
        return "没有 queries 列表"
    if not any(isinstance(it, dict) and any(isinstance(v, str) and v.strip() for v in (it.get("fr"), it.get("en")))
               for it in items):
        return "queries 里没有可用的查询"
    return None


class _CacheInfo(NamedTuple):
    hits: int
    misses: int
    maxsize: int
    currsize: int


_LLM_VARIANTS_MAXSIZE = 512
_LLM_VARIANTS_CACHE: OrderedDict[tuple[str, str, bool], tuple[str, ...]] = OrderedDict()
_LLM_VARIANTS_LOCK = threading.RLock()
_LLM_VARIANTS_HITS = 0
_LLM_VARIANTS_MISSES = 0
_BYPASS_REWRITE_CACHE: ContextVar[bool] = ContextVar("bypass_rewrite_cache", default=False)


@contextmanager
def bypass_rewrite_cache():
    """在当前线程/协程上下文内绕过进程级 _LLM_VARIANTS_CACHE（不读、不写、不清空全局缓存）。"""
    tok = _BYPASS_REWRITE_CACHE.set(True)
    try:
        yield
    finally:
        _BYPASS_REWRITE_CACHE.reset(tok)


def _clear_llm_variants_cache() -> None:
    global _LLM_VARIANTS_HITS, _LLM_VARIANTS_MISSES
    with _LLM_VARIANTS_LOCK:
        _LLM_VARIANTS_CACHE.clear()
        _LLM_VARIANTS_HITS = 0
        _LLM_VARIANTS_MISSES = 0


def _llm_variants_cache_info() -> _CacheInfo:
    with _LLM_VARIANTS_LOCK:
        return _CacheInfo(_LLM_VARIANTS_HITS, _LLM_VARIANTS_MISSES, _LLM_VARIANTS_MAXSIZE, len(_LLM_VARIANTS_CACHE))


def llm_variants(query: str, private: bool = False, *, refresh: bool = False) -> tuple[str, ...]:
    """调大模型改写，返回每条子查询的法语、英语说法。

    按完整改写配置（rewrite_profile）与公开/非公开权限（private）隔离内存缓存：
    - 同一配置与权限复用缓存；模型、提示词、术语表等影响改写结果的配置变化后自动隔离，不串用旧值；
    - refresh=True 时绕过旧缓存重新调用，成功后覆盖更新内存缓存，失败不覆盖旧值且允许重试；
    - 失败抛 LLMError 不写入缓存，由调用方走退路。"""
    global _LLM_VARIANTS_HITS, _LLM_VARIANTS_MISSES
    profile_key = rewrite_profile()[0]
    cache_key = (profile_key, query, bool(private))
    if not refresh:
        with _LLM_VARIANTS_LOCK:
            cached = _LLM_VARIANTS_CACHE.get(cache_key)
            if cached is not None:
                _LLM_VARIANTS_CACHE.move_to_end(cache_key)
                _LLM_VARIANTS_HITS += 1
                return cached
            _LLM_VARIANTS_MISSES += 1
    else:
        with _LLM_VARIANTS_LOCK:
            _LLM_VARIANTS_MISSES += 1

    # 无效输出在 chat_json 里就抛 LLMFormatError：不进调用缓存，也不进内存缓存，下次会重试
    data = chat_json(rewrite_prompt(query), role="rewrite", max_tokens=REWRITE_MAX_TOKENS, private=private,
                     check=check_rewrite)
    reason = check_rewrite(data)
    if reason:
        raise LLMError(f"改写结果无效：{reason}")
    items = data["queries"]
    out = []
    for it in items[:MAX_SUBQUERIES]:
        if isinstance(it, dict):
            out += [v.strip() for v in (it.get("fr"), it.get("en")) if isinstance(v, str) and v.strip()]
    result = tuple(out)
    with _LLM_VARIANTS_LOCK:
        _LLM_VARIANTS_CACHE[cache_key] = result
        _LLM_VARIANTS_CACHE.move_to_end(cache_key)
        while len(_LLM_VARIANTS_CACHE) > _LLM_VARIANTS_MAXSIZE:
            _LLM_VARIANTS_CACHE.popitem(last=False)
    return result


llm_variants.cache_clear = _clear_llm_variants_cache      # type: ignore[attr-defined]
llm_variants.cache_info = _llm_variants_cache_info        # type: ignore[attr-defined]


def _dedupe(items: list[str], exclude: str) -> list[str]:
    seen, out = {exclude.strip().lower()}, []
    for it in items:
        k = it.strip().lower()
        if k and k not in seen:
            seen.add(k)
            out.append(it.strip())
    return out


def rewrite(query: str, use_llm: bool = True, private: bool = False, *, refresh: bool = False) -> Rewrite:
    """原句 + 大模型改写；大模型不可用或失败 → 原句 + 术语表关键词；都没有 → 只用原句。
    只有 source == "llm" 是大模型改写成功的结果；评测的改写缓存只存这一种（evals/run_retrieval.py）。"""
    if _BYPASS_REWRITE_CACHE.get():
        return rewrite_uncached(query, use_llm=use_llm, private=private)
    failed = False
    if use_llm and has_key("rewrite"):
        try:
            raw = llm_variants(query, private, refresh=True) if refresh else llm_variants(query, private)
            variants = _dedupe(list(raw), query)
            if variants:
                return Rewrite(query, variants, "llm")
        except LLMError:
            pass
        failed = True
    gl = glossary_variants(query)
    if gl:
        return Rewrite(query, _dedupe(gl, query), "glossary")
    return Rewrite(query, [], "none(llm 失败)" if failed else "none")


# ---------- T08-M2：带历史的查询改写（单独函数，绝不修改首轮 PROMPT，绝不走单轮 lru_cache） ----------

PROMPT_WITH_HISTORY = """你是检索助手。把学生当前的对话提问补全为独立完整的问句，并改写成用于检索法国大学（Centrale Lille）规章制度的查询。
要求：
- 输出 JSON：{{"standalone": "补全后的完整问题", "uses_history": true 或 false, "queries": [{{"fr": "法语检索查询", "en": "英语检索查询"}}, ...]}}
- 如果当前问题省略了主语、对象或条件（例如"那什么时候结束？""费用呢？"），结合下方对话上文补全为独立问句，uses_history 设为 true
- 如果当前问题本身已经完整、或者已经切换了新话题，uses_history 设为 false，standalone 原样输出当前问题，不要加入上文内容或旧条件
- queries 规则与单轮一致：问一件事写 1 项，同时问几件不同的事每件各写 1 项，最多 3 项；只保留核心概念与具体对象，不要回答问题，不要加学校总名
- 如果问题涉及下面术语表里的概念，改写时使用表里的法语、英语用词
术语表：
{glossary}

对话上文（只用来理解指代，不含回答正文）：
上一问：{prev_standalone}
已知条件：{slots}

当前问题：{query}"""


@dataclass
class HistoryRewrite:
    rewrite: Rewrite
    standalone: str
    uses_history: bool


def history_rewrite_prompt(query: str, prev_standalone: str, slots_text: str) -> str:
    """带历史的改写提示：仅附上一轮补全问句与已知条件（不含任何回答正文）。"""
    # 术语提示同时看当前问题与上一问，避免省略追问漏掉关键术语
    hint = glossary_hint(f"{prev_standalone} {query}")
    return PROMPT_WITH_HISTORY.format(
        glossary=hint,
        prev_standalone=prev_standalone.strip(),
        slots=slots_text.strip() or "无",
        query=query.strip(),
    )


def check_history_rewrite(data: dict) -> str | None:
    """校验带历史改写的输出：除 queries 外，还要求非空 standalone 字符串与布尔 uses_history。"""
    base = check_rewrite(data)
    if base:
        return base
    st = data.get("standalone")
    if not isinstance(st, str) or not st.strip():
        return "缺少非空 standalone"
    if not isinstance(data.get("uses_history"), bool):
        return "uses_history 不是布尔值"
    return None


def rewrite_uncached(query: str, use_llm: bool = True, private: bool = False) -> Rewrite:
    """单轮提示的无缓存版改写：用于多轮规则替换后的 standalone 改写，绕过单轮 lru_cache 避免跨会话共享。"""
    q = query.strip()
    failed = False
    if use_llm and has_key("rewrite"):
        try:
            data = chat_json(
                rewrite_prompt(q),
                role="rewrite",
                max_tokens=REWRITE_MAX_TOKENS,
                private=private,
                check=check_rewrite,
            )
            reason = check_rewrite(data)
            if reason:
                raise LLMError(f"改写结果无效：{reason}")
            raw_variants: list[str] = []
            for it in data["queries"][:MAX_SUBQUERIES]:
                if isinstance(it, dict):
                    raw_variants += [
                        v.strip() for v in (it.get("fr"), it.get("en")) if isinstance(v, str) and v.strip()
                    ]
            variants = _dedupe(raw_variants, q)
            if variants:
                return Rewrite(q, variants, "llm")
        except LLMError:
            failed = True
    gl = glossary_variants(q)
    if gl:
        return Rewrite(q, _dedupe(gl, q), "glossary")
    return Rewrite(q, [], "none(llm 失败)" if failed else "none")


def rewrite_with_history(
    query: str,
    *,
    prev_standalone: str,
    slots_text: str = "无",
    use_llm: bool = True,
    private: bool = False,
) -> HistoryRewrite:
    """带历史的查询改写：复用原有改写模型调用，绕过单轮 llm_variants 的 lru_cache 避免跨会话串话。
    private 按实例权限传递，走供应商白名单与非公开授权检查。"""
    q = query.strip()
    failed = False
    if use_llm and has_key("rewrite"):
        try:
            prompt = history_rewrite_prompt(q, prev_standalone, slots_text)
            data = chat_json(
                prompt,
                role="rewrite",
                max_tokens=REWRITE_MAX_TOKENS,
                private=private,
                check=check_history_rewrite,
            )
            reason = check_history_rewrite(data)
            if reason:
                raise LLMError(f"带历史改写结果无效：{reason}")
            uses_history = bool(data["uses_history"])
            # 换话题（uses_history=False）时强制保持原问题，避免模型顺手带入无关上文
            standalone = data["standalone"].strip() if uses_history else q
            raw_variants: list[str] = []
            for it in data["queries"][:MAX_SUBQUERIES]:
                if isinstance(it, dict):
                    raw_variants += [
                        v.strip() for v in (it.get("fr"), it.get("en")) if isinstance(v, str) and v.strip()
                    ]
            variants = _dedupe(raw_variants, standalone)
            if variants:
                return HistoryRewrite(Rewrite(standalone, variants, "llm"), standalone=standalone, uses_history=uses_history)
        except LLMError:
            failed = True

    gl = glossary_variants(q)
    if gl:
        return HistoryRewrite(Rewrite(q, _dedupe(gl, q), "glossary"), standalone=q, uses_history=False)
    return HistoryRewrite(
        Rewrite(q, [], "none(llm 失败)" if failed else "none"),
        standalone=q,
        uses_history=False,
    )
