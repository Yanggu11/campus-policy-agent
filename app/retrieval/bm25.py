"""BM25 关键词检索。

为什么不用 PostgreSQL 自带的全文检索：它没有中文分词（见 docs/decisions/001）。
chunk 只有几千个，索引放内存就够；每次启动从数据库重建，几秒钟。
"""
import psycopg
from rank_bm25 import BM25Okapi

from app.retrieval.table_index import build_table_index_texts
from app.retrieval.tokenize import tokenize_doc, tokenize_query

K1, B = 1.5, 0.75  # rank_bm25 的默认值：k1 控制词频饱和速度，b 控制长文档惩罚力度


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


def access_filter(include_private: bool) -> str:
    # 访问控制在查询这一层做：数据库里可以有非公开文档，但对外实例永远查不到（手册 B-9 第 5 条）
    return "" if include_private else " WHERE v.access = 'public'"


def build_index(conn: psycopg.Connection, include_private: bool) -> BM25Index:
    rows = conn.execute(
        "SELECT c.chunk_id, c.text, c.lang FROM chunk c JOIN section s ON s.section_id = c.section_id "
        "JOIN document_version v ON v.doc_id = s.doc_id" + access_filter(include_private)
        + " ORDER BY c.chunk_id"
    ).fetchall()
    table_texts = build_table_index_texts(conn, include_private=include_private)
    return BM25Index(
        [r[0] for r in rows],
        [table_texts.get(r[0], r[1]) for r in rows],
        [r[2] for r in rows],
    )
