"""回答生成：检索结果编号 → 大模型只引用编号作答 → 代码校验编号、换成完整出处。

为什么引用由代码生成（schema 第 5 节）：文枢踩过坑，生成和校验两边各自约定引用格式，对不上就反复重写。
这里模型只写 [1] [2] 这样的编号，编号对应哪条原文、出处长什么样，全部由代码决定。

v0.1 的校验只做格式层面：编号是否存在、有没有标出处、依据是否已过期。
"引用的条款里确实有这个结论"留到 v0.5 的校验步骤。
"""
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Callable

from app.config import settings
from app.ingest.chunker import detect_lang
import time

from app.llm import LLMError, LLMFormatError, chat_json, collect, has_key
from app.retrieval.diversify import MAX_SECTION_CHARS
from app.retrieval.hits import Hit
from app.verify import Issue, check, check_with_meta
from app.version_status import needs_notice, source_note

# 一条结果最长多少字：长度在检索去重时就控制好了（按得分挑块），这里只是保险，正常不会再截
MAX_SOURCE_CHARS = MAX_SECTION_CHARS

SYSTEM = """你是法国 Centrale Lille 的校园制度问答助手，帮国际学生查学校规章、流程和生活信息。
规则：
1. 只根据下面编号的【资料】回答，不要用你自己的知识补充。资料里没写的数字、日期、金额、电话、网址、部门，一律不要写。
2. 每一句事实后面标上依据的资料编号，如 [1] 或 [2][3]。编号只能用资料里出现的。开头的结论句（"可以。""不能。"）也要标依据的编号；说两份资料一致或不一致时，两份的编号都要标。
3. 用和问题相同的语言回答（中文问题用中文，英文问题用英文，法文问题用法文）。关键的法语术语可以在括号里保留原文。
4. 资料不足以回答时，found 设为 false，answer 里简短说明没有找到依据；如果资料里提到了负责这件事的部门或联系方式，告诉用户可以去问哪里（同样要标编号）。
5. 原文里的限定条件（适用于哪个项目、哪类学生、什么时间，如"非工作时间""交换生""2026-27 学年"）要照写，不要省掉，也不要换成意思不同的词；要提写给别的项目或别的学生的规定，必须点明它适用于谁。
6. 同一件事资料之间说法不一致时（比如同一个数字不同），每种说法都写出来，说明各自来自哪份资料、什么日期；只有一份资料说法不同也要写。只有标了 archived 的资料才提醒"可能已过期"。
7. 简洁：先给结论，再分点补充。中文不超过 250 字，英文、法文不超过 180 词。
只输出 JSON：{"found": true 或 false, "answer": "回答正文"}"""

# Verifier V1（docs/verifier-design.md 第 4 节）：先判断够不够，再写正文。字段顺序是有意的：
# 自回归生成时先下判断再写答案，避免写完答案顺手给自己打 full
SYSTEM_V1 = SYSTEM.rsplit("\n只输出 JSON", 1)[0] + """
8. 写回答之前，先判断资料够不够。先找出用户明确问到的核心事项：问题里每个独立的小问，以及回答必须用到的关键条件（适用对象、金额、期限等）。sufficiency：full（每个核心事项都有依据）；partial（至少一个核心事项有依据，但有的没有）；none（没有一个核心事项能回答。资料里只有相关的背景信息、回答不了所问的任何一件事，也是 none）。missing：资料里没写的部分，用提问的语言，一条一句。missing_core：missing 里有没有用户明确问到的独立事项或关键条件，有 = true；只缺补充性的细节（更详细的联系方式、额外说明等）= false。missing_queries：把每个缺口写成法语和英语的检索关键词（每条 3–8 个词），用来再查资料。full 时 missing、missing_queries 是空列表，missing_core 为 false。
none 时 found 为 false，answer 先说明资料里没有能回答这个问题的依据，可以再补充有出处的相关背景（同样标编号），但不要把背景说成答案；partial 时 found 为 true，answer 先答有依据的部分，再说明哪几点资料里没写，不要猜。
只输出 JSON，字段按这个顺序：{"sufficiency": "full 或 partial 或 none", "missing": ["…"], "missing_core": true 或 false, "missing_queries": ["…"], "found": true 或 false, "answer": "回答正文"}"""

# 补检索后第二次生成用的短提示（12-12）：只保留充分性判断、引用和拒答要求；
# missing / missing_core / missing_queries 第二次已经用不到（不会再补检索），不让模型再写
SYSTEM_V1_SHORT = SYSTEM.rsplit("\n只输出 JSON", 1)[0] + """
8. 写回答之前，先判断资料够不够回答用户明确问到的核心事项（问题里每个独立的小问，以及回答必须用到的关键条件）。sufficiency：full（每个核心事项都有依据）；partial（至少一个有依据，但有的没有）；none（一个都回答不了，只有相关背景也是 none）。none 时 found 为 false，answer 先说明资料里没有能回答这个问题的依据，可以再补充有出处的相关背景（同样标编号），但不要把背景说成答案；partial 时 found 为 true，answer 先答有依据的部分，再说明哪几点资料里没写，不要猜。
只输出 JSON，字段按这个顺序：{"sufficiency": "full 或 partial 或 none", "found": true 或 false, "answer": "回答正文"}"""

# S4 工具选择提示（docs/agent-workflow.md 第 4 节）：仅在 G2 模式使用，不在原 V1 中开启
SYSTEM_G2 = SYSTEM_V1.rsplit("\n只输出 JSON", 1)[0] + """
9. 如果 sufficiency 为 partial 或 none，在 need 字段里提出下一步最多 2 个只读工具请求（full 时填 []）：
- {"tool": "search_more", "query": "3-8 个法语或英语检索词"}：缺另一件事或另一个条件；
- {"tool": "read_section", "source": N}：编号 N 的出处只是该节的一部分（如条件或例外不全），需要补读同节相邻内容；
- {"tool": "lookup_versions", "source": N, "academic_year": "2025-26"}：问题涉及特定学年、历史变更或版本适用性（没问具体学年时省略 academic_year）；
- {"tool": "stop", "reason": "out_of_scope" 或 "not_in_documents"}：问题明显不在校园制度范围内，或缺的细节按常理不会写在文档里，直接停止不再补查。
注意：source 只能填写上面【资料】中实际存在的编号；【补充说明】里的版本表仅供核对，不是可引用出处，不要为它编引用编号。
只输出 JSON，字段按这个顺序：{"sufficiency": "full 或 partial 或 none", "missing": ["…"], "missing_core": true 或 false, "missing_queries": ["…"], "need": [], "found": true 或 false, "answer": "回答正文"}"""

SUFFICIENCY = ("full", "partial", "none")
RETRY_POLICIES = ("all", "none", "key")    # 补检索策略，见 answer_verified
MAX_RETRY_CONTEXT = 10        # 补检索后最多几条进上下文（设计第 4 节：8 条放不下第 11 名的证据）

NOT_FOUND = {
    "zh": "抱歉，在已收录的学校文档里没有找到能回答这个问题的依据。建议直接咨询学校相关部门。",
    "en": "Sorry, I could not find anything in the indexed school documents that answers this question. "
          "Please contact the relevant school office.",
    "fr": "Désolé, je n'ai trouvé aucun passage des documents de l'école qui réponde à cette question. "
          "Merci de contacter le service concerné.",
}


@dataclass
class Answer:
    text: str
    found: bool
    sources: list[dict] = field(default_factory=list)    # 只包含回答里真正引用到的，按 [1] [2] … 重新编号
    warnings: list[str] = field(default_factory=list)
    error: str | None = None                             # 大模型调用失败时的原因
    raw: str = ""                                        # 模型原文（编号是检索结果的原编号），V3 重写时交回给模型
    cited: list[int] = field(default_factory=list)       # 引用到的检索结果原编号，按新编号顺序
    sufficiency: str | None = None                       # V1：full / partial / none；没开 V1 时为 None
    missing: list[str] = field(default_factory=list)
    missing_queries: list[str] = field(default_factory=list)
    missing_core: bool | None = None                     # V1：缺的是不是所问的独立事项或关键条件
    context: list[dict] = field(default_factory=list)    # 最终回答所用的全部资料（原编号）；评测判"无依据断言"用，接口不返回
    verify: dict = field(default_factory=dict)           # Verifier 走了哪些分支，接口和评测结果里都存
    need: object = field(default_factory=list)           # S4 G2：模型提出的原始 need 字段，交由 validate_need 校验


def question_lang(q: str) -> str:
    if re.search(r"[一-鿿]", q):
        return "zh"
    return detect_lang(q, "fr+en")


# 生成和评判（evals/run_answer.py）用同一句标记：评判看不到它时，"该资料已归档"会被误判成不支持。
# 出处后面的状态说明、要不要时效提醒，统一在 app/version_status.py


# 版本规则开启时，资料最前面加这一段（docs/version-chain.md 第 8 节）
VERSION_GUIDE = ("（出处后面的「版本」说明是系统按日期和问题里的学年判断的：优先用适用的版本回答；"
                 "用到标了「不是问题问的学年」「已被取代」「有更新的版本」「还没生效」「还没发布」「还没到它」的资料时，说明它是哪一版；"
                 "标了几个批次都有效的，分别说明并请用户确认属于哪一批。）")


def build_context(hits: list[Hit], extra_note: str = "") -> str:
    blocks = [VERSION_GUIDE] if any(h.version_note for h in hits) else []
    for i, h in enumerate(hits, 1):
        text = h.text if len(h.text) <= MAX_SOURCE_CHARS else h.text[:MAX_SOURCE_CHARS] + "……"
        blocks.append(f"[{i}] 出处：{h.citation}{source_note(h.validity, h.version_note, h.version_code)}\n{text}")
    if extra_note and extra_note.strip():
        blocks.append("【补充说明（仅供核对版本与适用范围，不是可引用出处，不要为其编引用编号）】\n" + extra_note.strip())
    return "\n\n".join(blocks)


_GROUP = re.compile(r"[\[【]\s*(\d+(?:\s*[,，、]\s*\d+)*)\s*[\]】]")   # [1]、[1, 3]、【2】都认
_ONE = re.compile(r"\[(\d+)\]")


def normalize_markers(text: str) -> str:
    """把 [1, 3]、【2】这类写法统一成 [1][3]、[2]。"""
    return _GROUP.sub(lambda m: "".join(f"[{n}]" for n in re.findall(r"\d+", m.group(1))), text)


def has_substantive_body(text: str) -> bool:
    """去掉全部引用编号后，按 Unicode 字符类别判断是否仍包含字母或数字（实质正文）。"""
    if not isinstance(text, str):
        return False
    cleaned = _ONE.sub("", normalize_markers(text))
    return any(unicodedata.category(ch)[0] in ("L", "N") for ch in cleaned)


def renumber(text: str, n_sources: int) -> tuple[str, list[int], list[int]]:
    """按第一次出现的顺序把编号改成 1、2、3……；不存在的编号删掉。

    返回 (新文本, 用到的原编号列表（按新编号顺序）, 不存在的原编号)。
    """
    text = normalize_markers(text)
    order, invalid = [], []
    for m in _ONE.finditer(text):
        n = int(m.group(1))
        if 1 <= n <= n_sources:
            if n not in order:
                order.append(n)
        elif n not in invalid:
            invalid.append(n)
    new_id = {old: i for i, old in enumerate(order, 1)}

    def sub(m):
        n = int(m.group(1))
        return f"[{new_id[n]}]" if n in new_id else ""
    text = _ONE.sub(sub, text)
    text = re.sub(r"(\[\d+\])(?:\1)+", r"\1", text)        # [1][1] → [1]
    text = re.sub(r"[ \t]+([。，、；：.,;:!?！？])", r"\1", text)   # 删掉编号后留下的"C ." → "C."
    return text.strip(), order, invalid


def source_entry(n: int, h: Hit) -> dict:
    cids = list(h.chunk_ids) if h.chunk_ids else ([h.chunk_id] if h.chunk_id else [])
    return {"n": n, "citation": h.citation, "doc_id": h.doc_id, "section_id": h.section_id,
            "chunk_ids": cids, "source_url": h.source_url,
            "validity": h.validity, "access": h.access, "also_in": h.also_in, "text": h.text,
            "version": h.version_code, "version_note": h.version_note.lstrip("｜")}


RETRY_TEMPERATURE = 0.2       # 温度 0 时同样的提示很可能原样再坏一次


def answer_checker(sufficiency: bool, *, require_substantive: bool = False):
    """生成的必要字段：found 是布尔值，answer 是字符串，found=true 时正文不能为空；V1 提示还要有合法的 sufficiency。
    {} 以前会被当成拒答存进缓存，现在算格式错误，重试一次，也不缓存。正常拒答（found=false）照样有效。
    require_substantive=True 时要求 found=true 的回答在清理引用标记和纯标点后仍有实质正文。"""
    def check(data: dict) -> str | None:
        if not isinstance(data.get("found"), bool):
            return "found 不是布尔值"
        if not isinstance(data.get("answer"), str):
            return "answer 不是字符串"
        if data["found"]:
            if require_substantive:
                if not has_substantive_body(data["answer"]):
                    return "found=true 但清理引用后无实质正文"
            elif not data["answer"].strip():
                return "found=true 但正文为空"
        if sufficiency and data.get("sufficiency") not in SUFFICIENCY:
            return "sufficiency 不合法"
        return None
    return check


_TRUSTED_ERROR_CODES = frozenset({
    "LLMError",
    "LLMFormatError",
    "HTTPStatusError",
    "ReadTimeout",
    "ConnectTimeout",
    "WriteTimeout",
    "PoolTimeout",
    "TimeoutException",
    "ConnectError",
    "RemoteProtocolError",
    "RequestError",
    "NetworkError",
    "JSONDecodeError",
    "ValueError",
    "KeyError",
    "IndexError",
    "TypeError",
})
_SAFE_FORMAT_REASONS = ("输出被截断", "JSON 格式有误", "返回的 JSON 不是对象", "输出缺必要字段", "格式异常")


def safe_format_reason(exc: LLMFormatError) -> str:
    """将格式异常映射为固定安全说明，绝不把原始异常文本或原文片段写入 warnings/error。"""
    if getattr(exc, "truncated", False):
        return "输出被截断"
    if isinstance(exc.__cause__, ValueError):
        return "JSON 格式有误"
    msg = str(exc)
    if msg.startswith("输出被截断"):
        return "输出被截断"
    if msg.startswith("返回的 JSON 不是对象"):
        return "返回的 JSON 不是对象"
    if msg.startswith("输出缺必要字段"):
        return "输出缺必要字段"
    if msg.startswith("JSONDecodeError"):
        return "JSON 格式有误"
    return "格式异常"


def safe_llm_error_code(exc: LLMError) -> str:
    """将大模型调用异常映射为可信错误码或固定安全说明，绝不透传未受控异常消息。"""
    if isinstance(exc, LLMFormatError):
        return safe_format_reason(exc)
    cause = exc.__cause__
    if cause is not None:
        cname = type(cause).__name__
        if cname in _TRUSTED_ERROR_CODES:
            return cname
    head = str(exc).split(":", 1)[0].strip()
    if head in _TRUSTED_ERROR_CODES:
        return head
    return "LLMError"


def call_with_format_retry(prompt: str, system: str = SYSTEM, private: bool = False,
                           check=None, max_retries: int = 1) -> tuple[dict, str | None]:
    """V0：模型输出格式不对（坏 JSON、截断）时重试一次；超时、HTTP 错误不重试，直接抛出。

    重试温度放到 0.2；截断引起的，max_tokens 加大一半。第二次仍失败就抛出，由调用方走 error 分支。
    max_retries=0 用于 G2 调用预算仅剩 1 次时禁止格式重试超支。
    返回 (结果, 第一次的脱敏格式原因；没重试时是 None)。
    """
    max_tokens = settings.answer_max_tokens
    try:
        return chat_json(prompt, role="answer", system=system, max_tokens=max_tokens, private=private,
                         check=check), None
    except LLMFormatError as e:
        if max_retries <= 0:
            raise
        first = safe_format_reason(e)
        if e.truncated:
            max_tokens = int(max_tokens * 1.5)
    data = chat_json(prompt, role="answer", system=system, max_tokens=max_tokens,
                     temperature=RETRY_TEMPERATURE, private=private, check=check)
    return data, first


def _str_list(v) -> list[str]:
    return [x.strip() for x in v if isinstance(x, str) and x.strip()] if isinstance(v, list) else []


def generate(q: str, hits: list[Hit], sufficiency: bool = False,
             feedback: tuple[str, list[str]] | None = None, short: bool = False,
             extra_note: str = "", system_override: str | None = None,
             max_format_retries: int = 1) -> Answer:
    """sufficiency：用 V1 的提示（先判断资料够不够）。feedback：(上一次的原文, 要改的地方)，V3 定向重写用。
    short：和 sufficiency 一起用，换成不要缺口字段的短提示（补检索后的第二次生成）。
    extra_note：单独传递给模型的版本对照等补充说明，不进入编号出处。"""
    lang = question_lang(q)
    if not hits:
        return Answer(NOT_FOUND[lang], False, warnings=["检索没有返回任何结果"])
    if not has_key("answer"):
        return Answer("", False, error="回答生成环节没有配置密钥（DEEPSEEK_API_KEY / QWEN_API_KEY），无法生成回答；下面是检索到的原文",
                      sources=[source_entry(i, h) for i, h in enumerate(hits, 1)])

    prompt = f"【资料】\n{build_context(hits, extra_note=extra_note)}\n\n【问题】\n{q}"
    if feedback:
        prev, fixes = feedback
        prompt += ("\n\n【你上一次的回答】\n" + prev + "\n\n【需要修改的地方】\n" + "\n".join(f"- {x}" for x in fixes)
                   + "\n只改上面列出的地方，其余内容和引用编号保持不变；仍按同样的 JSON 格式输出。")
    try:
        system = system_override if system_override is not None else ((SYSTEM_V1_SHORT if short else SYSTEM_V1) if sufficiency else SYSTEM)
        data, retried = call_with_format_retry(prompt, system, private=any(h.access != "public" for h in hits),
                                               check=answer_checker(sufficiency, require_substantive=True),
                                               max_retries=max_format_retries)
    except LLMError as e:
        return Answer("", False, error=f"大模型调用失败（{safe_llm_error_code(e)}）；下面是检索到的原文",
                      sources=[source_entry(i, h) for i, h in enumerate(hits, 1)])

    raw = data.get("answer") if isinstance(data.get("answer"), str) else ""
    suff = data.get("sufficiency") if sufficiency and data.get("sufficiency") in SUFFICIENCY else None
    raw_found = data.get("found")
    all_sources = [source_entry(i, h) for i, h in enumerate(hits, 1)]
    if not isinstance(raw_found, bool) or not isinstance(data.get("answer"), str):
        return Answer("", False, sources=all_sources,
                      error="大模型调用失败（输出缺必要字段）；下面是检索到的原文",
                      context=all_sources)
    text, order, invalid = renumber(raw, len(hits))
    if raw_found and suff != "none" and not has_substantive_body(text):
        bad_warnings = []
        if retried:
            bad_warnings.append(f"第一次输出格式有误，已重试一次（{retried}）")
        if invalid:
            bad_warnings.append(f"去掉了不存在的引用编号：{invalid}")
        return Answer("", False, sources=all_sources, warnings=bad_warnings,
                      error="大模型调用失败（输出缺必要字段）；下面是检索到的原文",
                      context=all_sources)
    found = raw_found and suff != "none"
    sources = [source_entry(i, hits[old - 1]) for i, old in enumerate(order, 1)]

    warnings = []
    if retried:
        warnings.append(f"第一次输出格式有误，已重试一次（{retried}）")
    if invalid:
        warnings.append(f"去掉了不存在的引用编号：{invalid}")
    if found and not order:
        warnings.append("回答没有标出处，可能不可靠")
    if any(needs_notice(s["validity"], s["version"]) for s in sources):
        warnings.append("部分依据不是当前适用的版本（旧版、已归档或适用于其他学年），请留意时效")
    if not found and not text:
        text = NOT_FOUND[lang]
    return Answer(text, found, sources, warnings, raw=normalize_markers(raw), cited=order, sufficiency=suff,
                  missing=_str_list(data.get("missing")) if suff else [],
                  missing_queries=_str_list(data.get("missing_queries")) if suff else [],
                  missing_core=(data.get("missing_core") is True) if suff else None,
                  context=[source_entry(i, h) for i, h in enumerate(hits, 1)],
                  need=data.get("need", []) if suff else [])


# ---------- Verifier：V1 补检索、V2 规则检查、V3 定向重写（docs/verifier-design.md 第 3 节） ----------

def _fix_note(i: Issue) -> str:
    """给模型看的修改要求（编号是检索结果的原编号）。"""
    if i.kind == "not_in_cited":
        return f"“{i.value}”{i.detail}：改成资料里的写法并标对编号，资料里没有就删掉这个数值。所在句子：{i.sentence}"
    if i.kind == "uncited_exact":
        return f"这句含有具体数值但没有标资料编号，补上编号（资料里没有就删掉数值）：{i.sentence}"
    if i.kind == "condition_mismatch":
        return f"“{i.value}”{i.detail}：请核对问题要求的条件（学年、学期、学院/项目、年级或事项），改为对应行的正确结论。所在句子：{i.sentence}"
    if i.kind == "version_mismatch":
        return f"“{i.value}”{i.detail}：请改为问题所问适用学年的正确结论并核对引用编号。所在句子：{i.sentence}"
    return "引用了标有 archived 的资料，正文要说明它是旧版本、可能已过期。"


def _partial_align_note(meta: dict | None) -> str | None:
    """部分核实（partial）时生成克制的待核实提示，不计为冲突、不触发重写或拒答。"""
    if not meta or meta.get("status") != "partial":
        return None
    vals = list(dict.fromkeys(
        str(c.get("value") or "").strip()
        for c in (meta.get("unverified_claims") or [])
        if str(c.get("value") or "").strip()
    ))
    if not vals:
        return "部分事实已完成条件核验，其余内容尚缺少可对齐条件记录，请核对原文"
    return f"部分事实已完成条件核验，以下内容尚缺少可对齐条件记录、待核实：{'、'.join(vals[:4])}"


def _user_note(i: Issue) -> str:
    """给用户看的警告（编号是回答里的新编号）。"""
    if i.kind == "not_in_cited":
        return f"“{i.value}”在所引原文中没有找到（{i.detail}），请以原文为准"
    if i.kind == "uncited_exact":
        return f"“{i.value}”没有标出处，请以原文为准"
    if i.kind == "condition_mismatch":
        return f"“{i.value}”可能与问题条件不符（{i.detail}），请核对原文"
    if i.kind == "version_mismatch":
        return f"“{i.value}”可能出自非适用学年版本（{i.detail}），请核对原文"
    return "部分依据是已归档的旧版本，回答里没有说明，可能已过期"


def should_retry(a: Answer, policy: str) -> bool:
    """补检索策略。all：partial、none 都补；none：只在 none 时补；key：none 补，partial 只在缺核心事项时补。"""
    if a.sufficiency == "none":
        return True
    if a.sufficiency == "partial":
        return policy == "all" or (policy == "key" and bool(a.missing_core))
    return False


class _Stages:
    """各阶段耗时和每次大模型调用的 token 用量，存进 verify["timing"] / verify["usage"]。"""

    def __init__(self):
        self.timing: dict[str, float] = {}
        self.usage: dict[str, list[dict]] = {}
        self.last_ms: int = 0

    def run(self, name: str, fn):
        t0 = time.perf_counter()
        with collect() as calls:
            out = fn()
        elapsed = time.perf_counter() - t0
        self.last_ms = round(elapsed * 1000)
        self.timing[name] = round(elapsed, 2)
        if calls:
            self.usage[name] = calls
        return out


def answer_verified(q: str, hits: list[Hit], more: Callable[[list[str], int], list[Hit]] | None = None,
                    v1: bool = True, v23: bool = True, retry: str = "all", short_retry: bool = False,
                    condition_align: bool | None = None,
                    on_event: Callable[[dict], None] | None = None) -> Answer:
    """生成 + Verifier。more(检索词, 最多几条)：补检索，返回第一轮没给过的新结果（app.retrieval.pipeline.retrieve_more）。
    retry：补检索策略（RETRY_POLICIES）。short_retry：补检索后的第二次生成用短提示 SYSTEM_V1_SHORT。
    阶段：generate_1 → retrieve_more → generate_2 → check → rewrite → check_final，各自计时、记 token。

    大模型调用最多 3 次：生成 1 次；资料不够时补检索后再生成 1 次；规则检查有问题时定向重写 1 次。
    on_event：可选进度回调（S6 SSE 推送用），仅推送脱敏后的阶段元数据，不改变回答与 verify 结构。
    """
    if retry not in RETRY_POLICIES:
        raise ValueError(f"未知的补检索策略：{retry}")
    info: dict = {"v1": v1, "v23": v23, "retry_policy": retry if v1 else None,
                  "short_retry": short_retry if v1 else None}
    st = _Stages()

    def emit(ev: dict) -> None:
        if on_event is not None:
            on_event(ev)

    def done(ans: Answer) -> Answer:
        info.update(timing=st.timing, usage=st.usage)
        ans.verify = info
        return ans

    emit({"stage": "generate", "status": "start", "round": 1})
    a = st.run("generate_1", lambda: generate(q, hits, sufficiency=v1))
    emit({"stage": "generate", "status": "done", "round": 1, "sufficiency": a.sufficiency,
          "found": a.found, "error": bool(a.error), "ms": st.last_ms})
    ctx = hits
    if a.error:
        return done(a)

    if v1:
        info.update(sufficiency=a.sufficiency, missing=a.missing, missing_core=a.missing_core, retrieval_retry=False)
        if should_retry(a, retry) and more is not None:
            keep = [hits[i - 1] for i in a.cited] if a.sufficiency == "partial" else []
            queries = a.missing_queries or a.missing
            emit({"stage": "tools", "status": "start", "round": 1, "tools": ["search_more"]})
            new = st.run("retrieve_more", lambda: more(queries, MAX_RETRY_CONTEXT - len(keep)))
            emit({"stage": "tools", "status": "done", "round": 1, "tools": ["search_more"],
                  "added": len(new), "ms": st.last_ms})
            info.update(retrieval_retry=True, retry_queries=queries, retry_added=len(new))
            if new:
                emit({"stage": "generate", "status": "start", "round": 2})
                b = st.run("generate_2", lambda: generate(q, keep + new, sufficiency=True, short=short_retry))
                info["sufficiency_after"] = b.sufficiency
                # 补检索后反而拒答、而第一次有部分回答时，保留第一次的
                used_retry = bool(not b.error and (b.found or not a.found))
                if used_retry:
                    a, ctx = b, keep + new
                    info["used_retry"] = True
                emit({"stage": "generate", "status": "done", "round": 2, "sufficiency": b.sufficiency,
                      "found": b.found, "error": bool(b.error), "used_retry": used_retry, "ms": st.last_ms})

    if v23 and a.found:
        use_cond = settings.verify_condition_align if condition_align is None else condition_align
        ctx_srcs = [source_entry(i, h) for i, h in enumerate(ctx, 1)]
        emit({"stage": "check", "status": "start"})

        def _do_check() -> tuple[list[Issue], list[Issue]]:
            legacy_issues = check(a.raw, ctx_srcs, condition_align=False)
            if not use_cond:
                return legacy_issues, legacy_issues
            all_issues = check(a.raw, ctx_srcs, question=q, condition_align=True)
            return legacy_issues, all_issues

        legacy_issues, issues = st.run("check", _do_check)
        info["issues_first"] = [asdict(i) for i in issues]
        emit({"stage": "check", "status": "done", "issues": len(issues), "ms": st.last_ms})
        # 零新增模型调用：仅当原规则本来就需要重写时才进入 rewrite（复用原有预算，可顺带附带新规则提示）
        if legacy_issues:
            emit({"stage": "rewrite", "status": "start"})
            c = st.run("rewrite", lambda: generate(q, ctx, sufficiency=v1, feedback=(a.raw, [_fix_note(i) for i in issues])))
            info["rewritten"] = bool(not c.error and c.found)
            if info["rewritten"]:
                a = c
            emit({"stage": "rewrite", "status": "done", "rewritten": info["rewritten"], "ms": st.last_ms})
        left, align_meta = st.run(
            "check_final",
            lambda: check_with_meta(a.text, a.sources, question=q, condition_align=use_cond),
        )
        info["issues_left"] = [asdict(i) for i in left]
        if align_meta is not None:
            info["condition_align"] = align_meta
        a.warnings += [_user_note(i) for i in left]
        pnote = _partial_align_note(align_meta)
        if pnote:
            a.warnings.append(pnote)
        emit({"stage": "check_final", "status": "done", "issues_left": len(left), "ms": st.last_ms})
    return done(a)
