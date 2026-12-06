"""FastAPI 入口：健康检查 + 检索（BM25 / 向量 / 混合）。打开 http://localhost:8001/docs 可以直接在网页上试。"""
from typing import Literal

import psycopg
from fastapi import FastAPI, Query

from app.config import settings
from app.db import connect
from app.retrieval.bm25 import BM25Index, build_index
from app.retrieval.diversify import diversify
from app.retrieval.embed import get_embedder
from app.retrieval.hits import fetch_hits
from app.retrieval.hybrid import rrf
from app.retrieval.tokenize import tokenize_query
from app.retrieval.vector import vector_search

app = FastAPI(title="Campus Policy Agent", version="0.0.3")

_index: BM25Index | None = None   # 第一次检索时从数据库建，入库后调 /index/reload 刷新


def check_db() -> str:
    """连得上数据库、而且 pgvector 扩展已经装好，才算 ok。"""
    try:
        with psycopg.connect(settings.database_url, connect_timeout=2) as conn:
            row = conn.execute(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            ).fetchone()
        return "ok" if row else "no-pgvector"
    except psycopg.OperationalError:
        return "down"


@app.get("/health")
def health() -> dict:
    # 数据库挂了也返回 200：接口本身活着，具体哪里坏了看字段，方便排查
    return {
        "status": "ok",
        "db": check_db(),
        "docs_dir_exists": settings.docs_dir.is_dir(),
        "include_private": settings.include_private,
    }


def get_index() -> BM25Index:
    global _index
    if _index is None:
        with connect() as conn:
            _index = build_index(conn, settings.include_private)
    return _index


@app.post("/index/reload")
def reload_index() -> dict:
    """入库以后调用，重建内存里的 BM25 索引。"""
    global _index
    _index = None
    return {"chunks": len(get_index().chunk_ids)}


def has_embeddings(conn) -> bool:
    return conn.execute("SELECT EXISTS (SELECT 1 FROM embedding WHERE model = %s)",
                        (settings.embedding_model,)).fetchone()[0]


@app.get("/search")
def search(q: str = Query(..., min_length=1, description="问题或关键词，中英法都可以"),
           k: int = Query(5, ge=1, le=20),
           mode: Literal["hybrid", "bm25", "vector"] = Query("hybrid", description="检索方式")) -> dict:
    n = max(30, k * 6)                     # 先多取一些候选（去重会合并掉一部分），再去重取前 k 条
    with connect() as conn:
        if mode != "bm25" and not has_embeddings(conn):
            mode = "bm25"                  # 还没生成向量时退回 BM25，返回里如实写明
        lists = []
        if mode in ("bm25", "hybrid"):
            lists.append(get_index().search(q, n))
        if mode in ("vector", "hybrid"):
            qvec = get_embedder(settings.embedding_model).encode([q])[0]
            lists.append(vector_search(conn, qvec, settings.embedding_model, n, settings.include_private))
        ranked = rrf(*lists) if len(lists) > 1 else lists[0]
        hits = diversify(fetch_hits(conn, ranked, settings.include_private), k)
    return {
        "query": q,
        "mode": mode,
        "tokens": tokenize_query(q),       # 返回分词结果，方便排查"为什么没搜到"
        "hits": [{"citation": h.citation, "score": h.score, "lang": h.lang, "validity": h.validity,
                  "access": h.access, "chunk_ids": h.chunk_ids, "also_in": h.also_in, "text": h.text}
                 for h in hits],
    }
