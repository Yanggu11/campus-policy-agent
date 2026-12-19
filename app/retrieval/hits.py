"""检索结果：不管是 BM25 还是向量检索，拿到 chunk_id 以后都回数据库取原文和引用信息（数据库才是事实来源）。"""
from dataclasses import dataclass, field

import psycopg
from psycopg.types.json import Jsonb


@dataclass
class Hit:
    chunk_id: str
    score: float
    text: str
    lang: str
    doc_id: str
    title: str
    path: list[str]
    page: int | None
    version: str | None
    effective_from: str | None
    validity: str
    access: str
    source_url: str
    section_id: str = ""
    seq: int = 0
    translation_of: str | None = None
    chunk_ids: list[str] = field(default_factory=list)   # 同一节合并后包含的所有 chunk
    also_in: list[str] = field(default_factory=list)     # 合并进来的另一种语言版本的引用
    version_code: str = ""          # 版本规则开启时的状态（app/retrieval/versioning.py）；没开时为空
    version_note: str = ""          # 给模型看的版本说明，接在出处后面
    added_by_version: bool = False  # 是版本规则从同族补进来的
    scope: dict = field(default_factory=dict)  # 适用范围（chunk.scope，如 {"campus": ["Lens"]}）

    @property
    def citation(self) -> str:
        """引用格式由代码生成，不让模型自己写（schema 第 5 节）。"""
        parts = [self.doc_id, self.title, " › ".join(self.path[1:]) or self.path[0]]
        if self.page:
            parts.append(f"p.{self.page}")
        if self.version or self.effective_from:
            parts.append(" ".join(p for p in [self.version, f"（{self.effective_from}）" if self.effective_from else ""] if p))
        return "[" + " · ".join(parts) + "]"


_SELECT = """
    SELECT c.chunk_id, c.text, c.lang, v.doc_id, f.title, s.path, s.page_start, v.version_label,
           v.effective_from::text, v.validity, v.access, v.source_url, s.section_id, c.seq, v.translation_of,
           c.scope
    FROM chunk c
    JOIN section s ON s.section_id = c.section_id
    JOIN document_version v ON v.doc_id = s.doc_id
    JOIN document_family f ON f.family_id = v.family_id
"""


def fetch_hits(conn: psycopg.Connection, ranked: list[tuple[str, float]], include_private: bool,
               campus: str | None = None) -> list[Hit]:
    """按 ranked 的顺序返回 Hit。访问级别这里再检查一遍（第二道检查，见 docs/decisions/002）。

    campus：用户明确指向的校区标准名。只保留未限定校区的通用块，以及适用校区包含该值的块；
    明确写给其他校区的块不进入候选，避免生成时把专属条款混入回答。
    """
    if not ranked:
        return []
    where = " WHERE c.chunk_id = ANY(%s)" + ("" if include_private else " AND v.access = 'public'")
    params: list = [[c for c, _ in ranked]]
    if campus:
        where += (" AND (c.scope->'campus' IS NULL OR c.scope->'campus' = 'null'::jsonb"
                  " OR c.scope->'campus' @> %s::jsonb)")
        params.append(Jsonb([campus]))
    rows = {r[0]: r for r in conn.execute(_SELECT + where, params)}
    hits = []
    for cid, score in ranked:
        r = rows.get(cid)
        if r:
            hits.append(Hit(cid, round(score, 4), *r[1:12], section_id=r[12], seq=r[13],
                            translation_of=r[14], chunk_ids=[cid], scope=dict(r[15] or {})))
    return hits
