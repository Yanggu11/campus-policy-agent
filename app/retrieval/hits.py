"""检索结果：不管是 BM25 还是向量检索，拿到 chunk_id 以后都回数据库取原文和引用信息（数据库才是事实来源）。"""
from dataclasses import dataclass, field

import psycopg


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
           v.effective_from::text, v.validity, v.access, v.source_url, s.section_id, c.seq, v.translation_of
    FROM chunk c
    JOIN section s ON s.section_id = c.section_id
    JOIN document_version v ON v.doc_id = s.doc_id
    JOIN document_family f ON f.family_id = v.family_id
"""


def fetch_hits(conn: psycopg.Connection, ranked: list[tuple[str, float]], include_private: bool) -> list[Hit]:
    """按 ranked 的顺序返回 Hit。访问级别这里再检查一遍（第二道检查，见 docs/decisions/002）。"""
    if not ranked:
        return []
    where = " WHERE c.chunk_id = ANY(%s)" + ("" if include_private else " AND v.access = 'public'")
    rows = {r[0]: r for r in conn.execute(_SELECT + where, ([c for c, _ in ranked],))}
    hits = []
    for cid, score in ranked:
        r = rows.get(cid)
        if r:
            hits.append(Hit(cid, round(score, 4), *r[1:12], section_id=r[12], seq=r[13],
                            translation_of=r[14], chunk_ids=[cid]))
    return hits
