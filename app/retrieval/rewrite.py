"""查询改写：检索前先把问题改成更容易搜到答案的说法。

为什么需要（实测见学习库 踩坑与决策 2026-12-07）：
- 一个中文词对应好几个英法近义词，选错了就搜不到。文档里"补考"只写作 rattrapage / seconde session，
  英文 make-up exam 一次都没出现；用它做向量检索，补考条款掉到第 134 名，BM25 直接为零。
- 问题里多出来的词会抢权重："补考怎么申请"被各种"申请流程"带偏，补考条款排第 20。

三层做法（按需调用，见决策 004 的消融）：
1. 术语表扩展（glossary.json，词都在文档里出现过）：命中就只用它，不调大模型
2. 大模型改写：只在术语表没命中时调用，法语、英语各一种说法
3. 原句一定保留：每种说法分别检索，最后 RRF 合并，改写跑偏了也有原句兜底

为什么命中术语表就不调大模型（13 题消融，2026-12-07）：
- 原句+术语表 12/13，再加上大模型反而 11/13：它生成的长句（"échec à un examen possibilité de…"）把排序带偏
- 大模型每次约 1.5 秒，而且 temperature=0 也不稳定，同一问题两次跑名次不同
- 它真正有用的是术语表覆盖不到的问题（make-up exam：20 名外 → 第 6）
"""
import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import httpx

from app.config import settings

GLOSSARY = json.loads((Path(__file__).parent / "glossary.json").read_text(encoding="utf-8"))

PROMPT = """你是检索助手。把学生的问题改写成用于检索法国大学（Centrale Lille）规章制度的查询。
要求：
- 输出 JSON：{{"fr": "法语检索查询", "en": "英语检索查询"}}
- 只保留问题的核心概念，去掉"怎么、如何、请问"这类词；不要回答问题
- 专有名词（CVEC、VLS-TS、A+ 等）原样保留；不要加学校名（每份文档都有，加了没有区分度）
- 如果问题涉及下面术语表里的概念（不管用哪种语言、哪种说法问），改写时使用表里的法语、英语用词（这些是文档里实际使用的词）
术语表：
{glossary}
问题：{query}"""


@dataclass
class Rewrite:
    original: str
    variants: list[str] = field(default_factory=list)   # 不含原句
    source: str = "none"                                  # none / glossary / llm / none(llm 失败)

    @property
    def queries(self) -> list[str]:
        return [self.original] + self.variants


def matched_entries(query: str) -> list[dict]:
    q = query.lower()
    return [e for e in GLOSSARY if any(z in q for z in e["zh"])]


def glossary_variants(query: str) -> list[str]:
    """命中术语表时，生成一条法语、一条英语关键词查询（只用文档里出现过的词）。"""
    entries = matched_entries(query)
    if not entries:
        return []
    fr = " ".join(t for e in entries for t in e["fr"])
    en = " ".join(t for e in entries for t in e["en"])
    return [fr, en]


@lru_cache(maxsize=512)
def llm_variants(query: str) -> tuple[str, ...]:
    """调大模型改写。同一个问题只调一次（缓存）。失败时抛异常，由调用方退回只用原句。"""
    # 只有术语表没命中中文说法时才会走到这里，所以附上整张表（只含术语，不含文档原文），
    # 让大模型自己对应英文、法文或换了说法的问题，比如 make-up exam → rattrapage
    hint = "\n".join(f"- {e['concept']}：法语 {', '.join(e['fr'])}；英语 {', '.join(e['en'])}" for e in GLOSSARY)
    resp = httpx.post(
        f"{settings.deepseek_base_url}/chat/completions",
        headers={"Authorization": f"Bearer {settings.deepseek_api_key}"},
        json={"model": settings.deepseek_model,
              "messages": [{"role": "user", "content": PROMPT.format(glossary=hint, query=query)}],
              "response_format": {"type": "json_object"},
              "max_tokens": 400, "temperature": 0},
        timeout=settings.rewrite_timeout,
    )
    resp.raise_for_status()
    data = json.loads(resp.json()["choices"][0]["message"]["content"])
    return tuple(v.strip() for v in (data.get("fr", ""), data.get("en", "")) if isinstance(v, str) and v.strip())


def _dedupe(items: list[str], exclude: str) -> list[str]:
    seen, out = {exclude.strip().lower()}, []
    for it in items:
        k = it.strip().lower()
        if k and k not in seen:
            seen.add(k)
            out.append(it.strip())
    return out


def rewrite(query: str, use_llm: bool = True) -> Rewrite:
    """术语表命中 → 原句 + 术语表；没命中 → 原句 + 大模型改写；大模型不可用 → 只用原句。"""
    gl = glossary_variants(query)
    if gl:
        return Rewrite(query, _dedupe(gl, query), "glossary")
    if use_llm and settings.deepseek_api_key:
        try:
            return Rewrite(query, _dedupe(list(llm_variants(query)), query), "llm")
        except (httpx.HTTPError, ValueError, KeyError):
            return Rewrite(query, [], "none(llm 失败)")
    return Rewrite(query, [], "none")
