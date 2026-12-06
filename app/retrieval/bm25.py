"""BM25 关键词检索。

为什么不用 PostgreSQL 自带的全文检索：它没有中文分词（见 docs/decisions/001）。
chunk 只有几千个，索引放内存就够；每次启动从数据库重建，几秒钟。
"""
from dataclasses import dataclass

import psycopg
from rank_bm25 import BM25Okapi

from app.retrieval.tokenize import tokenize_doc, tokenize_query

K1, B = 1.5, 0.75  # rank_bm25 的默认值：k1 控制词频饱和速度，b 控制长文档惩罚力度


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

    @property
    def citation(self) -> str:
        """引用格式由代码生成，不让模型自己写（schema 第 5 节）。"""
        parts = [self.doc_id, self.title, " › ".join(self.path[1:]) or self.path[0]]
        if self.page:
            parts.append(f"p.{self.page}")
        if self.version or self.effective_from:
            parts.append(" ".join(p for p in [self.version, f"（{self.effective_from}）" if self.effective_from else ""] if p))
        return "[" + " · ".join(parts) + "]"


class BM25Index:
    def __init__(self, chunk_ids: list[str], texts: list[str], langs: list[str]):
        self.chunk_ids = chunk_ids
        self.bm25 = BM25Okapi([tokenize_doc(t, l) for t, l in zip(texts, langs)], k1=K1, b=B) if texts else None

    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        if self.bm25 is None:
            return []
        scores = self.bm25.get_scores(tokenize_query(query))
        ranked = sorted(zip(self.chunk_ids, scores), key=lambda x: x[1], reverse=True)
        return [(cid, float(s)) for cid, s in ranked[:k] if s > 0]   # 一个查询词都没命中的不返回


_SELECT = """
    SELECT c.chunk_id, c.text, c.lang, v.doc_id, f.title, s.path, s.page_start, v.version_label,
           v.effective_from::text, v.validity, v.access, v.source_url
    FROM chunk c
    JOIN section s ON s.section_id = c.section_id
    JOIN document_version v ON v.doc_id = s.doc_id
    JOIN document_family f ON f.family_id = v.family_id
"""


def _access_filter(include_private: bool) -> str:
    # 访问控制在查询这一层做：数据库里可以有非公开文档，但对外实例永远查不到（手册 B-9 第 5 条）
    return "" if include_private else " WHERE v.access = 'public'"


def build_index(conn: psycopg.Connection, include_private: bool) -> BM25Index:
    rows = conn.execute(
        "SELECT c.chunk_id, c.text, c.lang FROM chunk c JOIN section s ON s.section_id = c.section_id "
        "JOIN document_version v ON v.doc_id = s.doc_id" + _access_filter(include_private)
        + " ORDER BY c.chunk_id"
    ).fetchall()
    return BM25Index([r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows])


def fetch_hits(conn: psycopg.Connection, ranked: list[tuple[str, float]], include_private: bool) -> list[Hit]:
    """拿到 chunk_id 以后回数据库取原文和引用信息：数据库才是事实来源。访问级别这里再检查一遍。"""
    if not ranked:
        return []
    where = " WHERE c.chunk_id = ANY(%s)" + ("" if include_private else " AND v.access = 'public'")
    rows = {r[0]: r for r in conn.execute(_SELECT + where, ([c for c, _ in ranked],))}
    hits = []
    for cid, score in ranked:
        r = rows.get(cid)
        if r:
            hits.append(Hit(cid, round(score, 3), r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11]))
    return hits
