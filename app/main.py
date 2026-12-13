"""FastAPI 入口：问答网页 + 健康检查 + 检索（查询改写 + BM25 / 向量 / 混合）+ 带引用的回答。

打开 http://localhost:8001/ 是问答网页；http://localhost:8001/docs 是接口文档，可以直接试每个接口。
"""
import threading
import time
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path

import psycopg
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from app.answer import answer_verified
from app.config import settings
from app.db import connect
from app.llm import check_llm_config, has_key, llm_summary
from app.retrieval.bm25 import BM25Index, build_index
from app.retrieval.embed import get_embedder
from app.retrieval.pipeline import Mode, retrieve, retrieve_more
from app.retrieval.tokenize import tokenize_query
from app.retrieval.versioning import lookup_versions

_index: BM25Index | None = None   # 第一次检索时从数据库建，入库后调 /index/reload 刷新
_lock = threading.Lock()          # 预热线程和请求可能同时第一次加载模型、建索引，加锁避免加载两遍


def embedder():
    with _lock:
        return get_embedder(settings.embedding_model)


def warm_up() -> None:
    """启动时在后台先加载向量模型、建 BM25 索引。

    不预热时，容器重启后的第一个问题要等 20 多秒（加载 BGE-M3），演示时很尴尬。
    放在后台线程里，不阻塞服务启动；预热失败（比如数据库还没起来）也不影响服务，第一次请求时再加载。
    """
    try:
        embedder().encode(["warmup"])
        get_index()
    except Exception as e:  # noqa: BLE001  预热只是优化，任何错误都不该让服务起不来
        print(f"预热失败，第一次请求时再加载：{type(e).__name__}: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    check_llm_config()          # 供应商不在白名单、或不允许接触非公开文档却开着 INCLUDE_PRIVATE：直接拒绝启动
    threading.Thread(target=warm_up, daemon=True).start()
    yield


app = FastAPI(title="Campus Policy Agent", version="0.1.0", lifespan=lifespan)

INDEX_HTML = Path(__file__).parent / "static" / "index.html"   # 单个静态页面，直接调 /ask，不需要前端构建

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


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(INDEX_HTML)


@app.get("/health")
def health() -> dict:
    # 数据库挂了也返回 200：接口本身活着，具体哪里坏了看字段，方便排查
    return {
        "status": "ok",
        "db": check_db(),
        "docs_dir_exists": settings.docs_dir.is_dir(),
        "include_private": settings.include_private,
        "llm": has_key("answer") and has_key("rewrite"),
        "llm_roles": llm_summary(),               # 各环节用哪家、哪个模型（不含密钥）
    }


def get_index() -> BM25Index:
    global _index
    with _lock:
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
           rewrite: bool = Query(True, description="检索前先做查询改写（大模型改写，术语表当提示；大模型不可用时用术语表关键词）"),
           as_of: date | None = Query(None, description="按哪天判断版本状态，默认今天（版本规则开启时才用）")) -> dict:
    with connect() as conn:
        res = retrieve(conn, get_index(), embedder,
                       settings.embedding_model, q, k, mode, rewrite, settings.include_private,
                       has_embeddings(conn), versions=settings.version_rules, as_of=as_of)
    return {
        "query": q,
        "mode": res.mode,
        "rewrite": {"source": res.rewrite.source, "queries": res.rewrite.queries},  # 实际拿去检索的几种说法
        "tokens": tokenize_query(q),       # 返回分词结果，方便排查"为什么没搜到"
        "hits": [{"citation": h.citation, "score": h.score, "lang": h.lang, "validity": h.validity,
                  "version": h.version_code, "version_note": h.version_note.lstrip("｜"), "access": h.access, "chunk_ids": h.chunk_ids, "also_in": h.also_in, "text": h.text}
                 for h in res.hits],
    }


@app.get("/ask")
def ask(q: str = Query(..., min_length=1, description="问题，中英法都可以；用提问的语言回答"),
        k: int = Query(None, ge=1, le=10, description="给大模型看几条检索结果，默认 6"),
        as_of: date | None = Query(None, description="按哪天判断版本状态（比如问去年的规定），默认今天")) -> dict:
    """检索 → 生成带引用的回答。回答里的 [n] 对应 sources 里同编号的出处。"""
    k = k or settings.answer_k
    t0 = time.perf_counter()
    with connect() as conn:
        vectors = has_embeddings(conn)
        res = retrieve(conn, get_index(), embedder, settings.embedding_model, q, k, "hybrid", True,
                       settings.include_private, vectors, versions=settings.version_rules, as_of=as_of)
        t1 = time.perf_counter()

        def more(queries: list[str], limit: int):
            return retrieve_more(conn, get_index(), embedder, settings.embedding_model, q, res.rewrite, queries,
                                 settings.include_private, vectors, exclude=res.hits, limit=limit,
                                 versions=settings.version_rules, as_of=as_of)
        ans = answer_verified(q, res.hits, more, v1=settings.verify_v1, v23=settings.verify_v23,
                              retry=settings.verify_retry, short_retry=settings.verify_short_retry)
    t2 = time.perf_counter()
    return {
        "query": q,
        "answer": ans.text,
        "found": ans.found,
        "sources": ans.sources,
        "warnings": ans.warnings,
        "error": ans.error,
        "verify": ans.verify,                       # Verifier 走了哪些分支（充分性、补检索、规则检查、重写）
        "rewrite": {"source": res.rewrite.source, "queries": res.rewrite.queries},
        "timing_ms": {"retrieve": round((t1 - t0) * 1000), "generate": round((t2 - t1) * 1000)},
    }


@app.get("/versions")
def versions(doc_id: str | None = Query(None, description="文档编号，如 cl-002"),
             family_id: str | None = Query(None, description="文档族编号；和 doc_id 二选一"),
             as_of: date | None = Query(None, description="按哪天判断状态，默认今天"),
             academic_year: str | None = Query(None, pattern=r"^\d{4}-\d{2}$", description="问的是哪一学年，如 2026-27")) -> dict:
    """查一份文档所在文档族的所有版本和各自状态（只读）。公开实例看不到非公开文档，查它和查不存在的文档结果一样。"""
    if not doc_id and not family_id:
        raise HTTPException(400, "doc_id 和 family_id 至少给一个")
    with connect() as conn:
        return lookup_versions(conn, doc_id, family_id, as_of, academic_year, settings.include_private)
