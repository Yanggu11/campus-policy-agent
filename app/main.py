"""FastAPI 入口：健康检查 + 检索（查询改写 + BM25 / 向量 / 混合）+ 带引用的回答。打开 http://localhost:8001/docs 可以直接在网页上试。"""
import time

import psycopg
from fastapi import FastAPI, Query

from app.answer import generate
from app.config import settings
from app.db import connect
from app.retrieval.bm25 import BM25Index, build_index
from app.retrieval.embed import get_embedder
from app.retrieval.pipeline import Mode, retrieve
from app.retrieval.tokenize import tokenize_query

app = FastAPI(title="Campus Policy Agent", version="0.1.0")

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
        "llm": bool(settings.deepseek_api_key),   # 查询改写和回答生成都用它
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
           mode: Mode = Query("hybrid", description="检索方式"),
           rewrite: bool = Query(True, description="检索前先做查询改写（大模型改写，术语表当提示；大模型不可用时用术语表关键词）")) -> dict:
    with connect() as conn:
        res = retrieve(conn, get_index(), lambda: get_embedder(settings.embedding_model),
                       settings.embedding_model, q, k, mode, rewrite, settings.include_private,
                       has_embeddings(conn))
    return {
        "query": q,
        "mode": res.mode,
        "rewrite": {"source": res.rewrite.source, "queries": res.rewrite.queries},  # 实际拿去检索的几种说法
        "tokens": tokenize_query(q),       # 返回分词结果，方便排查"为什么没搜到"
        "hits": [{"citation": h.citation, "score": h.score, "lang": h.lang, "validity": h.validity,
                  "access": h.access, "chunk_ids": h.chunk_ids, "also_in": h.also_in, "text": h.text}
                 for h in res.hits],
    }


@app.get("/ask")
def ask(q: str = Query(..., min_length=1, description="问题，中英法都可以；用提问的语言回答"),
        k: int = Query(None, ge=1, le=10, description="给大模型看几条检索结果，默认 6")) -> dict:
    """检索 → 生成带引用的回答。回答里的 [n] 对应 sources 里同编号的出处。"""
    k = k or settings.answer_k
    t0 = time.perf_counter()
    with connect() as conn:
        res = retrieve(conn, get_index(), lambda: get_embedder(settings.embedding_model),
                       settings.embedding_model, q, k, "hybrid", True, settings.include_private,
                       has_embeddings(conn))
    t1 = time.perf_counter()
    ans = generate(q, res.hits)
    t2 = time.perf_counter()
    return {
        "query": q,
        "answer": ans.text,
        "found": ans.found,
        "sources": ans.sources,
        "warnings": ans.warnings,
        "error": ans.error,
        "rewrite": {"source": res.rewrite.source, "queries": res.rewrite.queries},
        "timing_ms": {"retrieve": round((t1 - t0) * 1000), "generate": round((t2 - t1) * 1000)},
    }
