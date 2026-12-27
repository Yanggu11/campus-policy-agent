"""FastAPI 入口：问答网页 + 健康检查 + 检索（查询改写 + BM25 / 向量 / 混合）+ 带引用的回答。

打开 http://localhost:8001/ 是问答网页；http://localhost:8001/docs 是接口文档，可以直接试每个接口。
"""
import json
import queue
import threading
import time
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path

import psycopg
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse, Response
from pydantic import BaseModel, Field

from app.agent.chat import MAX_MESSAGE_CHARS, ChatError, ChatService, ChatTurnOutput
from app.agent.run import AskOptions, AskResult, Engine, answer_question
from app.agent.single_turn import (
    DirectConfigError,
    DirectUnavailableError,
    SingleTurnConfig,
    answer_direct,
    direct_single_turn_config,
    graph_single_turn_config,
    has_direct_vectors,
    validate_formal_profile,
    verify_index_digest,
)
from app.answer import _SAFE_FORMAT_REASONS, _TRUSTED_ERROR_CODES
from app.config import settings
from app.db import connect
from app.feedback import record, router as feedback_router
from app.llm import bypass_cache, collect, check_llm_config, has_key, llm_summary
from app.retrieval.bm25 import BM25Index, build_index
from app.retrieval.embed import get_embedder
from app.retrieval.pipeline import Mode, retrieve
from app.retrieval.rewrite import bypass_rewrite_cache
from app.retrieval.tokenize import tokenize_query
from app.retrieval.versioning import lookup_versions

_index: BM25Index | None = None   # 第一次检索时从数据库建，入库后调 /index/reload 刷新
_index_epoch: int = 0             # 每次 /index/reload 递增，供多轮会话标记旧证据失效
_lock = threading.Lock()          # 预热线程和请求可能同时第一次加载模型、建索引，加锁避免加载两遍
chat_service = ChatService()      # T08-M1 单进程内存有界会话管理（按 scope 隔离）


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
        print(f"预热失败，第一次请求时再加载：{type(e).__name__}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    check_llm_config()          # 供应商不在白名单、或不允许接触非公开文档却开着 INCLUDE_PRIVATE：直接拒绝启动
    threading.Thread(target=warm_up, daemon=True).start()
    yield


class _NoStoreChatMiddleware:
    """纯 ASGI 中间件：确保 /chat 的所有响应（含正常回答、追问、恢复、删除及 4xx 错误）均带 Cache-Control: no-store；
    非 /chat 路径（含 /ask/stream SSE 流）直接透传，不引入缓冲开销。"""

    def __init__(self, asgi_app):
        self.app = asgi_app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path") or ""
        if path != "/chat" and not path.startswith("/chat/"):
            await self.app(scope, receive, send)
            return

        async def send_with_no_store(message):
            if message.get("type") == "http.response.start":
                headers = [
                    (k, v) for k, v in message.get("headers", [])
                    if k.lower() != b"cache-control"
                ]
                headers.append((b"cache-control", b"no-store"))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_no_store)


app = FastAPI(title="Campus Policy Agent", version="0.1.0", lifespan=lifespan)
app.add_middleware(_NoStoreChatMiddleware)
app.include_router(feedback_router)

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
        "agent_engine": settings.agent_engine,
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
    """入库以后调用，重建内存里的 BM25 索引并递增 index_epoch（使多轮会话旧追问失效）。"""
    global _index, _index_epoch
    with _lock:
        _index = None
        _index_epoch += 1
        epoch = _index_epoch
    return {"chunks": len(get_index().chunk_ids), "index_epoch": epoch}


def has_embeddings(conn) -> bool:
    return has_direct_vectors(conn, settings.embedding_model, settings.include_private)


def has_direct_embeddings(conn) -> bool:
    return has_direct_vectors(conn, settings.embedding_model, settings.include_private)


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


_SAFE_STREAM_ERROR_CODES = frozenset({
    "DirectConfigError",
    "DirectUnavailableError",
    "RuntimeError",
    "ValueError",
    "TypeError",
    "KeyError",
    "TimeoutError",
    "ConnectionError",
    "OSError",
    "OperationalError",
    "DatabaseError",
    "InterfaceError",
    "DataError",
    "ProgrammingError",
    "LLMError",
    "LLMFormatError",
    "HTTPStatusError",
    "RequestError",
})
_SAFE_STATIC_ERRORS = (
    "回答生成环节没有配置密钥（DEEPSEEK_API_KEY / QWEN_API_KEY），无法生成回答；下面是检索到的原文",
    "已达到模型调用预算上限，无法继续生成回答",
)
_FORMAT_WARN_PREFIX = "第一次输出格式有误，已重试一次（"


def _sanitize_api_error(err: str | None) -> str | None:
    """对外接口与 SSE 错误脱敏：仅允许白名单内的可信错误码或固定安全提示，绝不回传原始异常文本。"""
    if not err:
        return None
    if err in _SAFE_STATIC_ERRORS:
        return err
    if err.startswith("大模型调用失败（") and "）；下面是检索到的原文" in err:
        inner = err[len("大模型调用失败（"):err.rfind("）；下面是检索到的原文")]
        head = inner.split(":", 1)[0].strip()
        if head in _TRUSTED_ERROR_CODES:
            return f"大模型调用失败（{head}）；下面是检索到的原文"
        if inner in _SAFE_FORMAT_REASONS:
            return f"大模型调用失败（{inner}）；下面是检索到的原文"
        return "大模型调用失败；下面是检索到的原文"
    return "请求处理异常，请稍后重试"


def _sanitize_warnings(warnings: list[str] | None) -> list[str]:
    """兜底脱敏 warnings 中的格式重试原因，确保即便来自旧对象也不会透传异常原文。"""
    out: list[str] = []
    for w in warnings or []:
        if isinstance(w, str) and w.startswith(_FORMAT_WARN_PREFIX) and w.endswith("）"):
            inner = w[len(_FORMAT_WARN_PREFIX):-1]
            if inner in _SAFE_FORMAT_REASONS:
                out.append(w)
            else:
                out.append("第一次输出格式有误，已重试一次")
        else:
            out.append(w)
    return out


def _safe_stream_error(exc: Exception) -> dict:
    """未捕获异常的脱敏错误载荷（仅保留白名单内的异常类型名，绝不暴露 str(exc)）。"""
    if isinstance(exc, DirectConfigError):
        return {"code": "DirectConfigError", "error": "单轮直答配置不符（例如 k 必须为 6 或配置冲突），请检查参数"}
    if isinstance(exc, DirectUnavailableError):
        return {"code": "DirectUnavailableError", "error": "单轮纯向量模式不可用（缺少可用向量、向量模型不符或索引摘要不符），未自动切换路径"}
    code = type(exc).__name__
    if code not in _SAFE_STREAM_ERROR_CODES:
        code = "InternalError"
    return {"code": code, "error": f"服务端处理请求失败（{code}），请稍后重试"}


def _build_ask_payload(q: str, r: AskResult, engine: Engine, *, as_of: date | None = None) -> dict:
    """/ask 与 /ask/stream 共用的最终响应结构，确保同步和流式返回一致。"""
    ans = r.answer
    eff_as_of = as_of or r.as_of or date.today()
    return {
        "query": q,
        "engine": engine,
        "as_of": eff_as_of.isoformat(),
        "answer": ans.text,
        "found": ans.found,
        "sources": ans.sources,
        "warnings": _sanitize_warnings(ans.warnings),
        "error": _sanitize_api_error(ans.error),
        "verify": ans.verify,                       # Verifier / Agent 走了哪些分支（充分性、补查、工具、规则检查、重写）
        "rewrite": {"source": r.rewrite.source, "queries": r.rewrite.queries},
        "timing_ms": {"retrieve": round(r.timing["retrieve"] * 1000), "generate": round(r.timing["generate"] * 1000)},
    }


def _resolve_single_turn_branch(
    k: int | None,
    as_of: date | None,
    engine: Engine | None,
) -> tuple[str, SingleTurnConfig | Engine]:
    """/ask 与 /ask/stream 共用的显式路径解析与前置配置校验（在获取 BM25 索引前识别 A）。

    - 解析为 direct（A）：构造共用单轮 A 配置（k 必须为 6，版本规则独立固定为 False，缺省基准日 2026-12-11）。
    - 显式传 engine=graph（C）：构造共用单轮 C 配置（关闭版本规则/条件核验/工具，缺省基准日 2026-12-11）。
    - 未传 engine 或显式传 legacy/agent：保留既有客户端兼容行为。
    """
    eff_engine: Engine = engine if engine is not None else settings.agent_engine  # type: ignore[assignment]
    if eff_engine == "direct":
        cfg = direct_single_turn_config(
            k=k,
            include_private=settings.include_private,
            as_of=as_of,
        )
        if cfg.strict_profile:
            validate_formal_profile(cfg, require_index_digest=True)
        return "direct", cfg
    if engine == "graph":
        cfg = graph_single_turn_config(
            k=k,
            include_private=settings.include_private,
            as_of=as_of,
            require_k6=bool(settings.single_turn_strict_profile),
        )
        if cfg.strict_profile:
            validate_formal_profile(cfg, require_index_digest=True)
        return "graph_explicit", cfg
    return "standard", eff_engine


def _execute_single_turn(
    conn: psycopg.Connection,
    q: str,
    k: int | None,
    as_of: date | None,
    engine: Engine | None,
    branch: tuple[str, SingleTurnConfig | Engine],
    *,
    on_event=None,
) -> tuple[AskResult, Engine, date]:
    """/ask 与 /ask/stream 共用的执行分支；direct 路径绝不调用 get_index() 或 prepare_question()。"""
    kind, spec = branch
    if kind == "direct":
        assert isinstance(spec, SingleTurnConfig)
        r = answer_direct(
            conn,
            embedder,
            settings.embedding_model,
            q,
            spec,
            has_vectors=has_direct_embeddings(conn),
            on_event=on_event,
        )
        return r, "direct", spec.as_of
    if kind == "graph_explicit":
        assert isinstance(spec, SingleTurnConfig)
        strict_c = bool(spec.strict_profile or spec.expected_index_digest)
        has_vec = has_direct_embeddings(conn) if strict_c else has_embeddings(conn)
        if strict_c:
            if not has_vec:
                raise DirectUnavailableError("单轮 C 模式缺少对应公开向量索引，禁止静默退化为 BM25")
            if spec.expected_index_digest:
                verify_index_digest(conn, settings.embedding_model, spec.include_private, spec.expected_index_digest)
            emb = embedder()
            emb_name = getattr(emb, "name", None)
            if emb_name and emb_name != settings.embedding_model:
                raise DirectUnavailableError(
                    f"已加载的向量模型与配置不符：期望 {settings.embedding_model}，实际 {emb_name}"
                )
        opts = AskOptions(
            k=spec.k,
            include_private=spec.include_private,
            has_vectors=has_vec,
            mode="hybrid",
            use_rewrite=True,
            dedupe=True,
            versions=False,
            as_of=spec.as_of,
            v1=True,
            v23=True,
            retry="all",
            short_retry=True,
            engine="graph",
            condition_align=False,
            function_calling=False,
        )
        with bypass_cache(), bypass_rewrite_cache():
            r = answer_question(conn, get_index(), embedder, settings.embedding_model, q, opts, on_event=on_event)
        return r, "graph", spec.as_of
    opts = AskOptions.from_settings(k=k, has_vectors=has_embeddings(conn), as_of=as_of, engine=engine)
    r = answer_question(conn, get_index(), embedder, settings.embedding_model, q, opts, on_event=on_event)
    return r, opts.engine, as_of or date.today()


def _sse_frame(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.get("/ask")
def ask(q: str = Query(..., min_length=1, description="问题，中英法都可以；用提问的语言回答"),
        k: int = Query(None, ge=1, le=10, description="给大模型看几条检索结果，默认 6（direct 模式固定为 6）"),
        as_of: date | None = Query(None, description="按哪天判断版本状态；单轮 direct/graph 显式路径缺省 2026-12-11"),
        engine: Engine | None = Query(None, description="可选覆盖编排引擎：direct / graph / legacy / agent，默认沿用 AGENT_ENGINE"),
        response: Response = None) -> dict:
    """检索 → 生成带引用的回答。回答里的 [n] 对应 sources 里同编号的出处。"""
    try:
        branch = _resolve_single_turn_branch(k, as_of, engine)
    except DirectConfigError as exc:
        raise HTTPException(400, str(exc)) from exc
    try:
        with connect() as conn, collect() as calls:
            r, used_engine, eff_as_of = _execute_single_turn(conn, q, k, as_of, engine, branch)
    except DirectConfigError as exc:
        raise HTTPException(400, str(exc)) from exc
    except DirectUnavailableError as exc:
        raise HTTPException(503, str(exc)) from exc
    if response is not None:
        response.headers["Cache-Control"] = "no-store"
    return record(_build_ask_payload(q, r, used_engine, as_of=eff_as_of), calls)


@app.get("/ask/stream")
def ask_stream(q: str = Query(..., min_length=1, description="问题，中英法都可以；用提问的语言回答"),
               k: int = Query(None, ge=1, le=10, description="给大模型看几条检索结果，默认 6（direct 模式固定为 6）"),
               as_of: date | None = Query(None, description="按哪天判断版本状态；单轮 direct/graph 显式路径缺省 2026-12-11"),
               engine: Engine | None = Query(None, description="可选覆盖编排引擎：direct / graph / legacy / agent，默认沿用 AGENT_ENGINE")) -> StreamingResponse:
    """SSE 进度流版问答：按真实执行阶段推送 stage 事件，结束时推送与 /ask 结构一致的 done 事件（异常时推送脱敏 error 事件）。"""
    try:
        branch = _resolve_single_turn_branch(k, as_of, engine)
    except DirectConfigError as exc:
        raise HTTPException(400, str(exc)) from exc

    ev_queue: queue.Queue[tuple[str, dict] | None] = queue.Queue()
    cancelled = threading.Event()

    def push(event: str, payload: dict) -> None:
        if not cancelled.is_set():
            ev_queue.put((event, payload))

    def worker() -> None:
        try:
            with connect() as conn, collect() as calls:
                r, used_engine, eff_as_of = _execute_single_turn(
                    conn, q, k, as_of, engine, branch,
                    on_event=lambda ev: push("stage", ev),
                )
            if not cancelled.is_set():
                push("done", record(_build_ask_payload(q, r, used_engine, as_of=eff_as_of), calls))
        except Exception as exc:  # noqa: BLE001  SSE 流内不能裸抛栈或原文，统一转脱敏 error 事件
            push("error", _safe_stream_error(exc))
        finally:
            ev_queue.put(None)

    threading.Thread(target=worker, daemon=True).start()

    def event_gen():
        last_sent = time.monotonic()
        try:
            while True:
                try:
                    item = ev_queue.get(timeout=0.5)
                except queue.Empty:
                    if time.monotonic() - last_sent >= 15.0:
                        last_sent = time.monotonic()
                        yield ": keepalive\n\n"
                    continue
                if item is None:
                    break
                ev_name, payload = item
                last_sent = time.monotonic()
                yield _sse_frame(ev_name, payload)
        finally:
            cancelled.set()

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream; charset=utf-8",
        headers={"Cache-Control": "no-cache, no-store", "X-Accel-Buffering": "no"},
    )


class ChatRequest(BaseModel):
    message: str | None = Field(default=None, max_length=MAX_MESSAGE_CHARS)
    session_id: str | None = None
    as_of: date | None = None
    k: int | None = Field(default=None, ge=1, le=10)
    clarify_choice: str | None = None
    pending_id: str | None = None
    enable_clarify: bool = False


class ChatDeleteRequest(BaseModel):
    session_id: str | None = None


def _reject_session_in_url(request: Request) -> None:
    """硬约束：会话令牌绝不能出现在 URL 查询参数中。"""
    for bad in ("session_id", "session", "token"):
        if bad in request.query_params:
            raise HTTPException(400, "会话令牌不允许放在 URL 中，请放在请求体或 X-Chat-Session 请求头")


def _format_chat_response(out: ChatTurnOutput) -> dict:
    base = {
        "status": out.status,
        "session_id": out.session_id,
        "session_reset": out.session_reset,
        "turn": out.turn,
        "message": out.message,
        "standalone": out.standalone,
        "lang": out.lang,
        "as_of": out.as_of.isoformat(),
        "index_epoch": out.index_epoch,
        "engine": "graph",
        "slots": out.slots,
        "slots_used": out.slots_used,
        "uses_history": out.uses_history,
        "resolution_mode": out.resolution_mode,
        "cancelled_pending": out.cancelled_pending,
        "triggered_rule": out.triggered_rule,
        "boundary_note": out.boundary_note,
        "calls": out.calls,
    }
    if out.status == "clarify":
        return base | {"pending_id": out.pending_id, "clarify": out.clarify}
    return base | {
        "answer": out.answer,
        "found": out.found,
        "sources": out.sources,
        "warnings": _sanitize_warnings(out.warnings),
        "error": _sanitize_api_error(out.error),
        "verify": out.verify,
        "rewrite": out.rewrite,
        "timing_ms": out.timing_ms,
    }


@app.post("/chat")
def chat(req: ChatRequest, request: Request,
         x_chat_session: str | None = Header(default=None, alias="X-Chat-Session")) -> dict:
    """T08-M1 多轮会话接口：消息与会话令牌均在请求体/请求头中传递，不进入 URL；内部复用 G1。"""
    _reject_session_in_url(request)
    sid = req.session_id or x_chat_session
    try:
        with connect() as conn, collect() as calls:
            opts = AskOptions.from_settings(
                k=req.k, has_vectors=has_embeddings(conn), as_of=req.as_of, engine="graph",
            )
            if req.clarify_choice is not None:
                if not sid:
                    raise HTTPException(400, "恢复追问必须提供会话令牌")
                out = chat_service.resume_clarify(
                    conn, get_index(), embedder, settings.embedding_model,
                    session_id=sid, choice=req.clarify_choice, opts=opts,
                    pending_id=req.pending_id, index_epoch=_index_epoch,
                )
            else:
                if req.message is None:
                    raise HTTPException(400, "提问内容不能为空")
                out = chat_service.send_message(
                    conn, get_index(), embedder, settings.embedding_model,
                    req.message, opts, session_id=sid, pending_id=req.pending_id,
                    index_epoch=_index_epoch, enable_clarify=req.enable_clarify,
                )
    except ChatError as exc:
        raise HTTPException(exc.status_code, exc.message) from exc
    return record(_format_chat_response(out), calls)


@app.delete("/chat")
def delete_chat(request: Request,
                body: ChatDeleteRequest | None = None,
                x_chat_session: str | None = Header(default=None, alias="X-Chat-Session")) -> dict:
    """显式删除当前实例范围内的会话并清理暂停线程；会话令牌只走请求头或请求体，不进入 URL。"""
    _reject_session_in_url(request)
    sid = x_chat_session or (body.session_id if body is not None else None)
    if not sid:
        raise HTTPException(400, "缺少会话令牌（请通过 X-Chat-Session 请求头或请求体传入）")
    try:
        deleted = chat_service.delete_session(include_private=settings.include_private, session_id=sid)
    except ChatError as exc:
        raise HTTPException(exc.status_code, exc.message) from exc
    return {"deleted": deleted}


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
