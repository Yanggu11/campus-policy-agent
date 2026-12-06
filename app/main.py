"""FastAPI 入口：健康检查 + BM25 检索。打开 http://localhost:8001/docs 可以直接在网页上试。"""
import psycopg
from fastapi import FastAPI, Query

from app.config import settings
from app.db import connect
from app.retrieval.bm25 import BM25Index, build_index, fetch_hits
from app.retrieval.tokenize import tokenize_query

app = FastAPI(title="Campus Policy Agent", version="0.0.2")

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


@app.get("/search")
def search(q: str = Query(..., min_length=1, description="问题或关键词，中英法都可以"),
           k: int = Query(5, ge=1, le=20)) -> dict:
    ranked = get_index().search(q, k)
    with connect() as conn:
        hits = fetch_hits(conn, ranked, settings.include_private)
    return {
        "query": q,
        "tokens": tokenize_query(q),       # 返回分词结果，方便排查"为什么没搜到"
        "hits": [{"citation": h.citation, "score": h.score, "lang": h.lang, "validity": h.validity,
                  "access": h.access, "chunk_id": h.chunk_id, "text": h.text} for h in hits],
    }
