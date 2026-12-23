"""T08-M1 多轮对话会话骨架、隔离与有界状态管理（C1 + 独立有界会话表）。

设计约束（见 docs/multiturn-design.md 与 TASKS.md T08 复核结论）：
- 导入 LangGraph 之前及每次执行前强制关闭 LangSmith 追踪，防止会话状态外传。
- 当前版本 InMemorySaver 在 durability="exit" 下 20 次调用会保留 20 份快照且 prune() 未实现，
  仅 delete_thread() 可彻底清空 storage / writes / blobs。
  因此采用两层分离设计：
  1. 有界会话管理层（SessionStore）：按 (scope, session_id) 隔离保存最近 8 轮用户问题、
     槽位条件与引用元数据（doc_id / chunk_ids / content_hash / version_code），绝不保存回答正文；
     提供单会话非阻塞并发锁、闲置 TTL 过期、LRU 容量淘汰与显式删除。
  2. 每待答问题独立执行线程（C1 StateGraph + InMemorySaver）：每个新问题分配独立 turn_thread_id，
     暂停追问（interrupt）时保留该线程；一旦完成、恢复完成、换题取消、索引刷新失效、删除、过期或淘汰，
     立即调用 checkpointer.delete_thread(turn_thread_id) 清空快照。
- 会话令牌仅由服务端 secrets.token_urlsafe(16) 生成，绝不进入 URL，也绝不写入日志。
- 首轮无历史且关闭追问时，内部直接复用 prepare_question + answer_prepared(engine="graph")，
  模型请求序列、回答、引用与分支和单轮 G1 完全一致。
"""
from __future__ import annotations

import hashlib
import secrets
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Callable, Literal, TypedDict

import psycopg

from app.agent.graph import disable_langsmith

# 必须在导入 langgraph / checkpointer 之前先强制关闭 LangSmith 追踪
disable_langsmith()

from langchain_core.runnables import RunnableConfig  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.graph import END, START, StateGraph  # noqa: E402
from langgraph.types import Command, interrupt  # noqa: E402

from app.agent.ambiguity import (  # noqa: E402
    GateDecision,
    collect_row_semesters,
    evaluate_gate,
    format_row_semester_note,
    is_full_new_question,
    parse_typed_clarify_reply,
)
from app.agent.run import AskOptions, AskResult, Prepared, answer_prepared, prepare_question  # noqa: E402
from app.agent.slots import (  # noqa: E402
    SlotExtraction,
    add_school_to_rewrite,
    drop_irrelevant_school_variants,
    drop_mismatched_slot_variants,
    ensure_slot_in_rewrite,
    extract_slots,
    format_slots_for_prompt,
    merge_user_slots,
    relevant_school_for_query,
    resolve_anaphora_in_message,
    resolve_slot_anaphora,
    slot_value_in_text,
    try_rule_followup,
)
from app.agent.tools import ToolCtx, versions_for  # noqa: E402
from app.answer import Answer, question_lang  # noqa: E402
from app.llm import collect  # noqa: E402
from app.retrieval.bm25 import BM25Index  # noqa: E402
from app.retrieval.embed import Embedder  # noqa: E402
from app.retrieval.hits import Hit  # noqa: E402
from app.retrieval.rewrite import Rewrite, rewrite_uncached, rewrite_with_history  # noqa: E402

Scope = Literal["pub", "priv"]

MAX_TURNS = 8
MAX_SESSIONS = 200
SESSION_TTL_SECONDS = 1800.0
MAX_MESSAGE_CHARS = 500
C1_RECURSION_LIMIT = 12


def scope_for(include_private: bool) -> Scope:
    return "priv" if include_private else "pub"


# ---------- 异常定义（脱敏、绝不携带 session_id） ----------

class ChatError(Exception):
    """会话层基础异常（不含敏感令牌或文档原文）。"""
    def __init__(self, code: str, message: str, status_code: int = 400):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


class SessionBusyError(ChatError):
    def __init__(self) -> None:
        super().__init__("session_busy", "当前会话有正在处理的请求，请稍后再试", status_code=409)


class SessionCapacityError(ChatError):
    def __init__(self) -> None:
        super().__init__("session_capacity_full", "当前并发会话已达上限，请稍后再试", status_code=503)


class InvalidResumeError(ChatError):
    pass


# ---------- 可 JSON 序列化转换（避免自定义 dataclass 进入 checkpointer 白名单问题） ----------

def hit_to_dict(h: Hit) -> dict[str, Any]:
    return {
        "chunk_id": h.chunk_id,
        "score": float(h.score),
        "text": h.text,
        "lang": h.lang,
        "doc_id": h.doc_id,
        "title": h.title,
        "path": list(h.path),
        "page": h.page,
        "version": h.version,
        "effective_from": h.effective_from.isoformat() if isinstance(h.effective_from, date) else None,
        "validity": h.validity,
        "access": h.access,
        "source_url": h.source_url,
        "section_id": h.section_id,
        "seq": int(h.seq),
        "also_in": list(h.also_in),
        "chunk_ids": list(h.chunk_ids),
        "version_code": h.version_code,
        "version_note": h.version_note,
        "scope": dict(h.scope or {}),
    }


def dict_to_hit(d: dict[str, Any]) -> Hit:
    eff = d.get("effective_from")
    return Hit(
        chunk_id=d["chunk_id"],
        score=float(d["score"]),
        text=d["text"],
        lang=d["lang"],
        doc_id=d["doc_id"],
        title=d["title"],
        path=list(d.get("path") or []),
        page=d.get("page"),
        version=d.get("version"),
        effective_from=date.fromisoformat(eff) if isinstance(eff, str) and eff else None,
        validity=d["validity"],
        access=d["access"],
        source_url=d.get("source_url"),
        section_id=d.get("section_id", ""),
        seq=int(d.get("seq", 0)),
        also_in=list(d.get("also_in") or []),
        chunk_ids=list(d.get("chunk_ids") or []),
        version_code=d.get("version_code", ""),
        version_note=d.get("version_note", ""),
        scope=dict(d.get("scope") or {}),
    )


def rewrite_to_dict(rw: Rewrite) -> dict[str, Any]:
    return {"original": rw.original, "variants": list(rw.variants), "source": rw.source}


def dict_to_rewrite(d: dict[str, Any]) -> Rewrite:
    return Rewrite(original=d["original"], variants=list(d.get("variants") or []), source=d.get("source", "none"))


def source_citations_meta(sources: list[dict[str, Any]], index_epoch: int) -> list[dict[str, Any]]:
    """只提取可追溯引用元数据（含正文摘要哈希），绝不保存回答正文或原文段落。"""
    out: list[dict[str, Any]] = []
    for s in sources:
        txt = s.get("text") or ""
        c_hash = hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16] if txt else ""
        out.append({
            "doc_id": s.get("doc_id") or "",
            "chunk_ids": list(s.get("chunk_ids") or []),
            "content_hash": c_hash,
            "version_code": s.get("version") or "",
            "citation": s.get("citation") or "",
            "index_epoch": index_epoch,
        })
    return out


# ---------- 有界会话管理层（最近 8 轮，不含回答正文） ----------

@dataclass
class TurnRecord:
    """单轮有界历史：仅存用户问句、条件与引用元数据，绝不存回答正文。"""
    turn: int
    message: str
    standalone: str
    lang: str
    slots_used: dict[str, dict[str, Any]]
    citations: list[dict[str, Any]]
    clarify: dict[str, str] | None = None


@dataclass
class PendingTurn:
    """暂停追问中的待答问题上下文（指向独立执行线程，完成/取消/过期/淘汰时立即清理）。"""
    pending_id: str
    turn_thread_id: str
    turn: int
    message: str
    standalone: str
    lang: str
    slot: str
    question: str
    options: list[dict[str, str]]
    index_epoch: int
    created_at: float

    def allowed_values(self) -> set[str]:
        return {str(o["value"]) for o in self.options if isinstance(o, dict) and "value" in o}


@dataclass
class SessionRecord:
    session_id: str
    scope: Scope
    as_of: date
    index_epoch: int
    created_at: float
    last_active_at: float
    slots: dict[str, dict[str, Any]] = field(default_factory=dict)
    turns: list[TurnRecord] = field(default_factory=list)
    pending: PendingTurn | None = None
    next_turn: int = 1
    next_thread_seq: int = 1
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def allocate_thread_id(self) -> str:
        seq = self.next_thread_seq
        self.next_thread_seq += 1
        return f"{self.scope}:{self.session_id}:q{seq}"

    def append_turn(self, record: TurnRecord, max_turns: int = MAX_TURNS) -> None:
        self.turns.append(record)
        if len(self.turns) > max_turns:
            del self.turns[:-max_turns]


class SessionStore:
    """进程内有界会话表：scope 隔离 + TTL 过期 + LRU 淘汰 + 单会话并发锁。"""

    def __init__(
        self,
        *,
        max_sessions: int = MAX_SESSIONS,
        ttl_seconds: float = SESSION_TTL_SECONDS,
        max_turns: int = MAX_TURNS,
        clock: Callable[[], float] | None = None,
        on_cleanup_thread: Callable[[str], None] | None = None,
    ):
        self.max_sessions = max(1, max_sessions)
        self.ttl_seconds = max(0.0, ttl_seconds)
        self.max_turns = max(1, max_turns)
        self._clock = time.monotonic if clock is None else clock
        self._on_cleanup_thread = on_cleanup_thread
        self._mu = threading.Lock()
        self._sessions: OrderedDict[tuple[Scope, str], SessionRecord] = OrderedDict()

    def set_cleanup_hook(self, fn: Callable[[str], None]) -> None:
        self._on_cleanup_thread = fn

    def _cleanup_threads(self, thread_ids: list[str]) -> None:
        if not thread_ids or self._on_cleanup_thread is None:
            return
        for tid in thread_ids:
            self._on_cleanup_thread(tid)

    def _is_expired(self, rec: SessionRecord, now: float) -> bool:
        return (now - rec.last_active_at) > self.ttl_seconds

    def _purge_expired_locked(self, now: float) -> list[str]:
        cleaned: list[str] = []
        expired_keys: list[tuple[Scope, str]] = []
        for key, rec in self._sessions.items():
            if self._is_expired(rec, now) and rec.lock.acquire(blocking=False):
                try:
                    if rec.pending is not None:
                        cleaned.append(rec.pending.turn_thread_id)
                        rec.pending = None
                    expired_keys.append(key)
                finally:
                    rec.lock.release()
        for key in expired_keys:
            self._sessions.pop(key, None)
        return cleaned

    def _evict_lru_locked(self) -> list[str]:
        cleaned: list[str] = []
        while len(self._sessions) >= self.max_sessions:
            evicted = False
            for key, rec in list(self._sessions.items()):
                if rec.lock.acquire(blocking=False):
                    try:
                        if rec.pending is not None:
                            cleaned.append(rec.pending.turn_thread_id)
                            rec.pending = None
                        self._sessions.pop(key, None)
                        evicted = True
                    finally:
                        rec.lock.release()
                    break
            if not evicted:
                break
        return cleaned

    def purge_expired(self) -> int:
        now = self._clock()
        with self._mu:
            before = len(self._sessions)
            cleaned = self._purge_expired_locked(now)
            removed = before - len(self._sessions)
        self._cleanup_threads(cleaned)
        return removed

    def acquire_or_create(
        self,
        scope: Scope,
        session_id: str | None,
        *,
        as_of: date | None,
        index_epoch: int,
    ) -> tuple[SessionRecord, bool]:
        """获取现有同范围会话，或由服务端新生成会话令牌。

        - 客户端传入未知、已过期或跨范围的 session_id 时绝不沿用，而是新开会话并标记 session_reset=True。
        - 同一会话已有在途请求时立即抛 SessionBusyError（HTTP 409）。
        - 会话表满员且无空闲会话可淘汰时拒绝新建，抛 SessionCapacityError（HTTP 503）。
        - 任何正常或异常路径在释放全局锁后都执行已收集过期/淘汰线程的清理回调。
        """
        now = self._clock()
        cleaned: list[str] = []
        try:
            with self._mu:
                cleaned.extend(self._purge_expired_locked(now))
                key = (scope, session_id) if session_id else None
                rec = self._sessions.get(key) if key is not None else None
                if rec is not None:
                    if not rec.lock.acquire(blocking=False):
                        raise SessionBusyError()
                    rec.last_active_at = now
                    self._sessions.move_to_end(key)  # type: ignore[arg-type]
                    session_reset = False
                else:
                    cleaned.extend(self._evict_lru_locked())
                    if len(self._sessions) >= self.max_sessions:
                        raise SessionCapacityError()
                    new_id = secrets.token_urlsafe(16)
                    while (scope, new_id) in self._sessions:
                        new_id = secrets.token_urlsafe(16)
                    rec = SessionRecord(
                        session_id=new_id,
                        scope=scope,
                        as_of=as_of or date.today(),
                        index_epoch=index_epoch,
                        created_at=now,
                        last_active_at=now,
                    )
                    rec.lock.acquire()
                    self._sessions[(scope, new_id)] = rec
                    session_reset = bool(session_id)
        finally:
            self._cleanup_threads(cleaned)
        return rec, session_reset

    def acquire_existing(self, scope: Scope, session_id: str | None) -> SessionRecord:
        """恢复追问时严格查找现有同范围未过期会话；找不到抛 InvalidResumeError(409)。"""
        now = self._clock()
        cleaned: list[str] = []
        try:
            with self._mu:
                cleaned.extend(self._purge_expired_locked(now))
                rec = self._sessions.get((scope, session_id)) if session_id else None
                if rec is None:
                    raise InvalidResumeError("session_not_found", "会话不存在或已过期，请重新提问", status_code=409)
                if not rec.lock.acquire(blocking=False):
                    raise SessionBusyError()
                rec.last_active_at = now
                self._sessions.move_to_end((scope, session_id))  # type: ignore[arg-type]
        finally:
            self._cleanup_threads(cleaned)
        return rec

    def delete(self, scope: Scope, session_id: str) -> bool:
        """仅删除当前 scope 内的会话并清理其暂停线程；跨范围返回 False（不暴露存在性）。"""
        now = self._clock()
        cleaned: list[str] = []
        deleted = False
        try:
            with self._mu:
                cleaned.extend(self._purge_expired_locked(now))
                key = (scope, session_id)
                rec = self._sessions.get(key)
                if rec is not None:
                    if not rec.lock.acquire(blocking=False):
                        raise SessionBusyError()
                    try:
                        if rec.pending is not None:
                            cleaned.append(rec.pending.turn_thread_id)
                            rec.pending = None
                        self._sessions.pop(key, None)
                        deleted = True
                    finally:
                        rec.lock.release()
        finally:
            self._cleanup_threads(cleaned)
        return deleted

    def get_snapshot(self, scope: Scope, session_id: str) -> SessionRecord | None:
        """测试与只读检查辅助：严格按 scope 返回会话记录（过期则先清理）。"""
        now = self._clock()
        cleaned: list[str] = []
        with self._mu:
            cleaned.extend(self._purge_expired_locked(now))
            rec = self._sessions.get((scope, session_id))
        self._cleanup_threads(cleaned)
        return rec

    def count(self, scope: Scope | None = None) -> int:
        with self._mu:
            if scope is None:
                return len(self._sessions)
            return sum(1 for (sc, _) in self._sessions if sc == scope)


# ---------- C1 会话图（每待答问题独立线程，内层原样复用 G1） ----------

class _C1State(TypedDict, total=False):
    message: str
    standalone: str
    lang: str
    slots: dict[str, dict[str, Any]]
    slots_used: dict[str, dict[str, Any]]
    anaphora_slots: dict[str, dict[str, Any]]
    extracted_slots: dict[str, str]
    extracted_sources: dict[str, str]
    is_correction_only: bool
    resolution_mode: str            # first_turn / rule / llm_history
    uses_history: bool
    rewrite_data: dict[str, Any] | None
    hits_data: list[dict[str, Any]]
    mode: str
    timing_retrieve: float
    calls_rewrite: int
    calls_generate: int
    extra_notes: list[str]
    unresolved_columns: tuple[str, ...]
    row_semesters: dict[str, str | None]
    row_hints: dict[str, str]
    triggered_rule: str | None
    boundary_note: str | None
    clarified: bool
    clarify_result: dict[str, str] | None
    answer_payload: dict[str, Any] | None
    citations_meta: list[dict[str, Any]]
    timing_generate: float


GateFn = Callable[[str, list[Hit], dict[str, dict[str, Any]]], dict[str, Any] | None]


def _c1_resolve(state: _C1State, config: RunnableConfig) -> dict[str, Any]:
    cfg = config["configurable"]
    msg = state["message"]
    turn_no = int(cfg.get("turn", 1))
    prev_standalone: str | None = cfg.get("prev_standalone")
    prev_slots_used: dict[str, dict[str, Any]] = dict(cfg.get("prev_slots_used") or {})
    existing_slots: dict[str, dict[str, Any]] = dict(state.get("slots") or {})

    # 槽位只从用户原话与显式纠正提取，绝不从模型改写或模型回答提取
    extraction = extract_slots(msg)
    merged_slots = merge_user_slots(existing_slots, extraction, turn_no)
    current_turn_slots = {k: dict(merged_slots[k]) for k in extraction.values if k in merged_slots}
    # 仅在本轮之前已有用户确认槽位时解析明确指示代词回指（0 次模型调用，不写会话槽位）
    anaphora = (
        resolve_slot_anaphora(msg, merged_slots, explicit_values=dict(extraction.values))
        if prev_standalone
        else {}
    )

    if not prev_standalone:
        return {
            "standalone": msg,
            "lang": question_lang(msg),
            "slots": merged_slots,
            "slots_used": current_turn_slots,
            "anaphora_slots": anaphora,
            "extracted_slots": dict(extraction.values),
            "extracted_sources": dict(extraction.sources),
            "is_correction_only": extraction.is_correction_only,
            "resolution_mode": "first_turn",
            "uses_history": False,
        }

    rule_standalone = try_rule_followup(msg, prev_standalone, extraction)
    if rule_standalone is not None:
        used_slots = {k: dict(v) for k, v in prev_slots_used.items()}
        used_slots.update(current_turn_slots)
        return {
            "standalone": rule_standalone,
            "lang": question_lang(rule_standalone),
            "slots": merged_slots,
            "slots_used": used_slots,
            "anaphora_slots": anaphora,
            "extracted_slots": dict(extraction.values),
            "extracted_sources": dict(extraction.sources),
            "is_correction_only": extraction.is_correction_only,
            "resolution_mode": "rule",
            "uses_history": True,
        }

    return {
        "standalone": msg,
        "lang": question_lang(msg),
        "slots": merged_slots,
        "slots_used": current_turn_slots,
        "anaphora_slots": anaphora,
        "extracted_slots": dict(extraction.values),
        "extracted_sources": dict(extraction.sources),
        "is_correction_only": extraction.is_correction_only,
        "resolution_mode": "llm_history",
        "uses_history": False,
    }


def _c1_retrieve(state: _C1State, config: RunnableConfig) -> dict[str, Any]:
    cfg = config["configurable"]
    opts: AskOptions = cfg["opts"]
    res_mode = state.get("resolution_mode", "first_turn")
    standalone = state["standalone"]
    uses_history = bool(state.get("uses_history", False))
    slots = dict(state.get("slots") or {})
    slots_used = dict(state.get("slots_used") or {})
    prev_standalone: str | None = cfg.get("prev_standalone")
    prev_slots_used: dict[str, dict[str, Any]] = dict(cfg.get("prev_slots_used") or {})
    ext = SlotExtraction(
        values=dict(state.get("extracted_slots") or {}),
        sources=dict(state.get("extracted_sources") or {}),  # type: ignore[arg-type]
        is_correction_only=bool(state.get("is_correction_only")),
    )

    rw_override: Rewrite | None = cfg.get("rw")
    extra_rw_calls: list[dict] = []
    anaphora = {k: dict(v) for k, v in (state.get("anaphora_slots") or {}).items()}
    if res_mode == "first_turn":
        # 首轮无历史：完全沿用单轮 prepare_question 路径，不改变提示词、缓存与请求序列
        prepared: Prepared = prepare_question(
            cfg["conn"],
            cfg["index"],
            cfg["get_embedder"],
            cfg["model"],
            standalone,
            opts,
            rw=rw_override,
            clock=cfg.get("clock"),
        )
    else:
        if rw_override is not None:
            rw_use = rw_override
        elif res_mode == "rule":
            # 规则替换已补全 standalone（0 次额外模型调用）；改写绕过单轮 lru_cache 确保会话隔离
            with collect() as extra_rw_calls:
                rw_use = rewrite_uncached(standalone, use_llm=opts.use_rewrite, private=opts.include_private)
        else:
            # 复杂追问：复用原有那次改写调用，绕过单轮 lru_cache，按实例传 private
            with collect() as extra_rw_calls:
                hrw = rewrite_with_history(
                    state["message"],
                    prev_standalone=prev_standalone or "",
                    slots_text=format_slots_for_prompt(slots),
                    use_llm=opts.use_rewrite,
                    private=opts.include_private,
                )
            rw_use = hrw.rewrite
            standalone = hrw.standalone
            uses_history = hrw.uses_history
            if uses_history:
                merged_used = {k: dict(v) for k, v in prev_slots_used.items()}
                merged_used.update(slots_used)
                slots_used = merged_used
            else:
                # 换话题：绝不携带上一轮无关槽位
                slots_used = {k: dict(slots[k]) for k in ext.values if k in slots}

        detected_slots: dict[str, str] = {}
        if res_mode != "rule" and anaphora:
            # 明确校区回指：模型补全已包含已确认校区时保留其完整补全（学期/年级/询问事项等）；
            # 仅当模型漏掉该校区条件时才用用户原句+已确认值确定性修复。
            resolved_campus = str((anaphora.get("campus") or {}).get("value") or "")
            if not slot_value_in_text(standalone, resolved_campus):
                standalone = resolve_anaphora_in_message(state["message"], anaphora)
                uses_history = True
                rw_use = Rewrite(
                    standalone,
                    [v for v in rw_use.variants if v.strip().lower() != standalone.strip().lower()],
                    rw_use.source,
                )
            else:
                uses_history = True
            detected_slots = extract_slots(standalone).values
            # 本轮真正保留的条件：明确回指校区 + 本句提取值 + 完成问句中仍实际出现的已确认条件
            focused = set(anaphora) | set(ext.values)
            kept: dict[str, dict[str, Any]] = {}
            for k, v in slots_used.items():
                if k in focused or (isinstance(v, dict) and detected_slots.get(k) == v.get("value")):
                    kept[k] = v
            for k, entry in anaphora.items():
                if k in slots:
                    kept[k] = dict(slots[k])
            slots_used = kept

        # 仅当当前问题明确与学院相关时将学院名写入检索查询（不做硬过滤）
        # 明确回指校区时默认不继承学院；若完成问句里模型确实保留了学院条件，则按相关处理。
        school = relevant_school_for_query(
            ext,
            uses_history=uses_history,
            prev_slots_used=prev_slots_used,
            active_slots=slots,
            anaphora_slots=anaphora if anaphora and "school" not in detected_slots else None,
        )
        rw_use = add_school_to_rewrite(rw_use, school)
        if anaphora:
            focused_all = set(anaphora) | set(ext.values) | set(detected_slots)
            if "school" not in focused_all:
                school_value = (slots.get("school") or {}).get("value")
                rw_use = drop_irrelevant_school_variants(rw_use, str(school_value) if school_value else None)
            # 当前问题明确回指的校区值必须保留在每条检索查询中（如"那个校区"解析出的 Lens），
            # 且丢弃写成同一槽位旧值/错误取值的残留变体。
            for slot, entry in anaphora.items():
                slot_value = str(entry.get("value") or "")
                rw_use = drop_mismatched_slot_variants(rw_use, slot, slot_value)
                rw_use = ensure_slot_in_rewrite(rw_use, slot, slot_value)
        prepared = prepare_question(
            cfg["conn"],
            cfg["index"],
            cfg["get_embedder"],
            cfg["model"],
            standalone,
            opts,
            rw=rw_use,
            clock=cfg.get("clock"),
        )

    all_rw_calls = list(extra_rw_calls) + list(prepared.rw_calls)
    calls_rw = len(all_rw_calls) if all_rw_calls else (
        1 if (rw_override is None and opts.use_rewrite and prepared.rewrite.source == "llm") else 0
    )

    return {
        "standalone": standalone,
        "lang": question_lang(standalone),
        "uses_history": uses_history,
        "slots_used": slots_used,
        "rewrite_data": rewrite_to_dict(prepared.rewrite),
        "hits_data": [hit_to_dict(h) for h in prepared.hits],
        "mode": prepared.mode,
        "timing_retrieve": prepared.timing_retrieve,
        "calls_rewrite": calls_rw,
    }


def _c1_gate(state: _C1State, config: RunnableConfig) -> dict[str, Any]:
    cfg = config["configurable"]
    if not cfg.get("enable_clarify"):
        return {}

    hits = [dict_to_hit(d) for d in (state.get("hits_data") or [])]
    slots = {k: dict(v) for k, v in (state.get("slots") or {}).items()}
    slots_used = {k: dict(v) for k, v in (state.get("slots_used") or {}).items()}
    already_clarified = bool(state.get("clarified", False))
    opts: AskOptions = cfg["opts"]
    rw = dict_to_rewrite(state["rewrite_data"]) if state.get("rewrite_data") else Rewrite(state["standalone"])

    extra_notes: list[str] = []
    row_semesters: dict[str, str | None] = {}
    row_hints: dict[str, str] = {}
    triggered_rule: str | None = None
    boundary_note: str | None = None
    payload: dict[str, Any] | None = None
    hits_changed = False

    gate_fn: GateFn | None = cfg.get("gate_fn")
    if gate_fn is not None:
        if not already_clarified:
            payload = gate_fn(state["standalone"], hits, slots)
    else:
        tool_ctx: ToolCtx | None = None
        if cfg.get("conn") is not None and hits:
            tool_ctx = ToolCtx.from_options(
                cfg["conn"], cfg["index"], cfg["get_embedder"], cfg["model"],
                state["standalone"], rw, hits, opts,
            )
        dec: GateDecision = evaluate_gate(
            cfg.get("conn"),
            hits,
            standalone=state["standalone"],
            lang=state.get("lang", "zh"),
            slots_used=slots_used,
            as_of=opts.as_of or date.today(),
            include_private=opts.include_private,
            already_clarified=already_clarified,
            tool_ctx=tool_ctx,
        )
        if dec.added_hits:
            added_ids = {h.chunk_id for h in dec.added_hits}
            hits = list(dec.added_hits) + [h for h in hits if h.chunk_id not in added_ids]
            hits_changed = True
        extra_notes.extend(dec.extra_notes)
        row_semesters.update(dec.row_semesters)
        row_hints.update(dec.row_hints)
        triggered_rule = dec.triggered_rule
        boundary_note = dec.boundary_note
        if dec.unresolved_columns:
            return {"unresolved_columns": dec.unresolved_columns,
                    "triggered_rule": dec.triggered_rule, "boundary_note": dec.boundary_note}
        payload = dec.clarify_payload

    def _ensure_row_semesters(cur_hits: list[Hit], force: bool = False) -> None:
        if not cur_hits:
            return
        if not force and not hits_changed and row_semesters and len(cur_hits) <= 6:
            return
        extra_sem, extra_hints = collect_row_semesters(cfg.get("conn"), cur_hits)
        for cid, sem in extra_sem.items():
            row_semesters.setdefault(cid, sem)
        for cid, hint in extra_hints.items():
            row_hints.setdefault(cid, hint)

    if not payload:
        _ensure_row_semesters(hits)
        return {
            "hits_data": [hit_to_dict(h) for h in hits],
            "extra_notes": extra_notes,
            "row_semesters": row_semesters,
            "row_hints": row_hints,
            "triggered_rule": triggered_rule,
            "boundary_note": boundary_note,
        }

    # 触发 LangGraph interrupt：暂停当前执行线程（0 次模型调用），恢复时原样重放至此处并立即拿到用户选择
    choice = interrupt(payload)
    slot = str(choice.get("slot") or payload.get("slot") or "")
    value = str(choice.get("value") or "")
    if slot and value and value != "all":
        entry = {"value": value, "source": "clarify", "turn": int(cfg.get("turn", 1))}
        slots[slot] = entry
        slots_used[slot] = dict(entry)
        if slot == "academic_year" and cfg.get("conn") is not None and hits:
            # 并行批次选定学年后，补入对应学年的段落与版本说明（0 次模型调用）
            tool_ctx = ToolCtx.from_options(
                cfg["conn"], cfg["index"], cfg["get_embedder"], cfg["model"],
                state["standalone"], rw, hits, opts,
            )
            v_res = versions_for(tool_ctx, hits[0], value)
            if v_res.note:
                extra_notes.append(v_res.note)
            if v_res.hits:
                added_ids = {h.chunk_id for h in v_res.hits}
                hits = list(v_res.hits) + [h for h in hits if h.chunk_id not in added_ids]
                hits_changed = True
        elif slot == "school":
            extra_notes.append(f"按用户追问选择：学院/项目={value}；如有多个年级请分别列出，不再追问。")
    elif value == "all":
        extra_notes.append("用户选择全部列出，请清晰分条列出资料中的全部适用情况。")

    _ensure_row_semesters(hits, force=hits_changed or not row_semesters)
    return {
        "hits_data": [hit_to_dict(h) for h in hits],
        "slots": slots,
        "slots_used": slots_used,
        "extra_notes": extra_notes,
        "row_semesters": row_semesters,
        "row_hints": row_hints,
        "triggered_rule": triggered_rule,
        "boundary_note": boundary_note,
        "clarified": True,
        "clarify_result": {"slot": slot, "chosen": value},
    }


def _count_generate_calls(verify: dict[str, Any], ans: Answer) -> int:
    usage = verify.get("usage") or {}
    total = sum(len(v) for v in usage.values() if isinstance(v, list))
    if total > 0:
        return total
    # 兼容直接 monkeypatch chat_json（未经过 collect）的单测场景
    n = 0
    for stage in ("generate_1", "generate_2", "rewrite"):
        if stage in (verify.get("timing") or {}):
            n += 1
    if n == 0 and (ans.found or ans.text or ans.error):
        n = 1
    return n


def _c1_answer(state: _C1State, config: RunnableConfig) -> dict[str, Any]:
    cfg = config["configurable"]
    opts: AskOptions = cfg["opts"]
    rw = dict_to_rewrite(state["rewrite_data"]) if state.get("rewrite_data") else Rewrite(state["standalone"])
    hits = [dict_to_hit(d) for d in (state.get("hits_data") or [])]
    if state.get("unresolved_columns"):
        labels = ", ".join(state["unresolved_columns"])
        message = {
            "en": f"I cannot match these columns to a school or programme. Please check the original table ({labels}).",
            "fr": f"Je ne peux pas associer ces colonnes à une école ou formation. Consultez le tableau original ({labels}).",
        }.get(state.get("lang"), f"暂时无法确认以下列对应的学院或项目，请核对原表（{labels}）。")
        return {
            "answer_payload": {"answer": message, "found": False, "sources": [],
                               "warnings": [], "error": None, "verify": {},
                               "rewrite": {"source": rw.source, "queries": rw.queries}},
            "citations_meta": [], "timing_generate": 0.0, "calls_generate": 0,
        }
    prepared = Prepared(
        question=state["standalone"],
        rewrite=rw,
        hits=hits,
        mode=state.get("mode", "hybrid"),  # type: ignore[arg-type]
        timing_retrieve=float(state.get("timing_retrieve") or 0.0),
    )
    # 仅在用户实际通过追问补充了具体槽位值时附加一行条件说明；首轮无追问时保持原问句一字不变
    q_for_answer = state["standalone"]
    clar = state.get("clarify_result")
    if clar and clar.get("slot") and clar.get("chosen") and clar.get("chosen") != "all":
        q_for_answer = f"{q_for_answer}\n（用户补充条件：{clar['slot']}={clar['chosen']}）"

    base_notes = [n for n in (state.get("extra_notes") or []) if n]
    row_semesters = dict(state.get("row_semesters") or {})
    row_hints = dict(state.get("row_hints") or {})
    if cfg.get("enable_clarify"):
        # 按每次实际送入生成的上下文动态补查新增表格行（如补检索新加入的表格行或首轮无表、补检索首次出现表格）
        # 并按当前 [1]..[N] 编号绑定学期说明；已检查过的首轮 chunk 不重复查库
        inspected_cids: set[str] = {
            cid
            for h in hits
            for cid in (h.chunk_ids if h.chunk_ids else ([h.chunk_id] if h.chunk_id else []))
        }

        def _build_note(cur_hits: list[Hit]) -> str:
            unseen = [
                h for h in cur_hits
                if any(
                    cid not in inspected_cids
                    for cid in (h.chunk_ids if h.chunk_ids else ([h.chunk_id] if h.chunk_id else []))
                )
            ]
            if unseen:
                new_sem, new_hints = collect_row_semesters(cfg.get("conn"), unseen)
                for cid, sem in new_sem.items():
                    row_semesters.setdefault(cid, sem)
                for cid, hint in new_hints.items():
                    row_hints.setdefault(cid, hint)
                for h in unseen:
                    for cid in (h.chunk_ids if h.chunk_ids else ([h.chunk_id] if h.chunk_id else [])):
                        inspected_cids.add(cid)
            parts = list(base_notes)
            sem_note = format_row_semester_note(cur_hits, row_semesters, row_hints=row_hints)
            if sem_note:
                parts.append(sem_note)
            return "\n".join(parts)

        extra_note_arg: str | Callable[[list[Hit]], str] = _build_note
    else:
        extra_note_arg = "\n".join(base_notes)

    res: AskResult = answer_prepared(
        cfg["conn"],
        cfg["index"],
        cfg["get_embedder"],
        cfg["model"],
        prepared,
        opts,
        question=q_for_answer,
        extra_note=extra_note_arg,
        clock=cfg.get("clock"),
    )
    ans: Answer = res.answer
    index_epoch = int(cfg.get("index_epoch", 0))
    return {
        "answer_payload": {
            "answer": ans.text,
            "found": ans.found,
            "sources": ans.sources,
            "warnings": ans.warnings,
            "error": ans.error,
            "verify": ans.verify,
            "rewrite": {"source": res.rewrite.source, "queries": res.rewrite.queries},
        },
        "citations_meta": source_citations_meta(ans.sources, index_epoch),
        "timing_generate": res.timing.get("generate", 0.0),
        "calls_generate": _count_generate_calls(ans.verify, ans),
    }


def _c1_commit(state: _C1State) -> dict[str, Any]:
    # 立即清空暂存检索结果与行片段，不把原文正文留存在状态中
    return {
        "hits_data": [],
        "unresolved_columns": (),
        "rewrite_data": None,
        "row_semesters": {},
        "row_hints": {},
    }


@dataclass
class ChatTurnOutput:
    status: Literal["completed", "clarify"]
    session_id: str
    session_reset: bool
    turn: int
    message: str
    standalone: str
    lang: str
    as_of: date
    index_epoch: int
    slots: dict[str, dict[str, Any]]
    slots_used: dict[str, dict[str, Any]] = field(default_factory=dict)
    uses_history: bool = False
    resolution_mode: str = "first_turn"
    cancelled_pending: bool = False
    triggered_rule: str | None = None
    boundary_note: str | None = None
    calls: dict[str, int] = field(default_factory=lambda: {"rewrite": 0, "clarify": 0, "generate": 0})
    # status == "completed"
    answer: str = ""
    found: bool = False
    sources: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    verify: dict[str, Any] = field(default_factory=dict)
    rewrite: dict[str, Any] = field(default_factory=dict)
    timing_ms: dict[str, int] = field(default_factory=dict)
    # status == "clarify"
    pending_id: str | None = None
    clarify: dict[str, Any] | None = None


class ChatService:
    """多轮会话服务：管理有界 SessionStore 与每待答问题独立的 C1 执行线程。"""

    def __init__(
        self,
        *,
        max_sessions: int = MAX_SESSIONS,
        ttl_seconds: float = SESSION_TTL_SECONDS,
        max_turns: int = MAX_TURNS,
        clock: Callable[[], float] | None = None,
        gate_fn: GateFn | None = None,
    ):
        disable_langsmith()
        self._clock = time.monotonic if clock is None else clock
        self._gate_fn = gate_fn
        self.checkpointer = InMemorySaver()
        self.store = SessionStore(
            max_sessions=max_sessions,
            ttl_seconds=ttl_seconds,
            max_turns=max_turns,
            clock=self._clock,
            on_cleanup_thread=self._delete_thread_safe,
        )
        self._graph = self._compile_graph()

    def _compile_graph(self):
        g = StateGraph(_C1State)
        g.add_node("resolve", _c1_resolve)
        g.add_node("retrieve", _c1_retrieve)
        g.add_node("gate", _c1_gate)
        g.add_node("answer", _c1_answer)
        g.add_node("commit", _c1_commit)
        g.add_edge(START, "resolve")
        g.add_edge("resolve", "retrieve")
        g.add_edge("retrieve", "gate")
        g.add_edge("gate", "answer")
        g.add_edge("answer", "commit")
        g.add_edge("commit", END)
        return g.compile(checkpointer=self.checkpointer)

    def _delete_thread_safe(self, thread_id: str) -> None:
        if thread_id:
            self.checkpointer.delete_thread(thread_id)

    def checkpoint_stats(self) -> dict[str, int]:
        """返回 InMemorySaver 当前真实线程数、快照数、writes 数与 blobs 数，供验收核查内存边界。"""
        storage = self.checkpointer.storage
        n_ckpts = sum(len(ns_map) for thread_map in storage.values() for ns_map in thread_map.values())
        return {
            "threads": len(storage),
            "checkpoints": n_ckpts,
            "writes": len(self.checkpointer.writes),
            "blobs": len(self.checkpointer.blobs),
        }

    def delete_session(self, *, include_private: bool, session_id: str) -> bool:
        return self.store.delete(scope_for(include_private), session_id)

    def _validate_pending_for_resume(
        self,
        rec: SessionRecord,
        *,
        pending_id: str | None,
        index_epoch: int,
        choice: str | None,
    ) -> tuple[PendingTurn, str]:
        """统一校验按钮恢复与打字恢复：pending 存在性、pending_id 绑定、线程存活、索引代数与合法选项。

        任何校验失败都不触发模型生成；pending_mismatch(409) 与 invalid_option(400) 保留当前合法待答问题。
        """
        pending = rec.pending
        if pending is None:
            raise InvalidResumeError("no_pending_clarify", "当前没有待回复的追问，请直接提问", status_code=409)
        clean_pid = pending_id.strip() if isinstance(pending_id, str) else ""
        if not clean_pid or clean_pid != pending.pending_id:
            raise InvalidResumeError("pending_mismatch", "缺少或错配待答问题编号，该追问已失效", status_code=409)
        if pending.turn_thread_id not in self.checkpointer.storage:
            rec.pending = None
            raise InvalidResumeError("thread_expired", "该待答问题的执行线程已失效，请重新提问", status_code=409)
        if pending.index_epoch != index_epoch:
            # 索引刷新后废弃旧证据与旧暂停线程，提示重新提问，不自动重跑
            self._delete_thread_safe(pending.turn_thread_id)
            rec.pending = None
            raise InvalidResumeError("stale_index", "资料索引已更新，原追问已失效，请重新提问", status_code=409)
        allowed = pending.allowed_values()
        clean_choice = choice.strip() if isinstance(choice, str) else ""
        if not clean_choice or (allowed and clean_choice not in allowed):
            raise InvalidResumeError("invalid_option", "所选选项不在允许范围内", status_code=400)
        return pending, clean_choice

    def send_message(
        self,
        conn: psycopg.Connection,
        index: BM25Index,
        get_embedder: Callable[[], Embedder],
        model: str,
        message: str,
        opts: AskOptions,
        *,
        session_id: str | None = None,
        pending_id: str | None = None,
        index_epoch: int = 0,
        enable_clarify: bool = False,
        gate_fn: GateFn | None = None,
        rw: Rewrite | None = None,
    ) -> ChatTurnOutput:
        """处理一轮用户提问（内部固定走 G1 graph，不改变单轮 /ask 逻辑）。"""
        clean_msg = message.strip()
        if not clean_msg:
            raise ChatError("empty_message", "提问内容不能为空", status_code=400)
        if len(clean_msg) > MAX_MESSAGE_CHARS:
            raise ChatError("message_too_long", f"提问长度不能超过 {MAX_MESSAGE_CHARS} 字", status_code=400)

        disable_langsmith()
        scope = scope_for(opts.include_private)
        rec, session_reset = self.store.acquire_or_create(
            scope, session_id, as_of=opts.as_of, index_epoch=index_epoch,
        )
        cancelled_pending = False
        thread_id = ""
        keep_thread = False
        discard_empty_session = False
        try:
            clean_pid = pending_id.strip() if isinstance(pending_id, str) else ""
            is_new_q = is_full_new_question(clean_msg)

            # 等待追问期间收到纯文本消息：打字回复与按钮恢复走统一的 pending_id / 索引 / 合法选项校验
            if rec.pending is not None:
                typed_choice = parse_typed_clarify_reply(clean_msg, rec.pending.slot, rec.pending.allowed_values())
                if typed_choice is not None or (clean_pid and not is_new_q):
                    pending, valid_choice = self._validate_pending_for_resume(
                        rec, pending_id=pending_id, index_epoch=index_epoch, choice=typed_choice,
                    )
                    thread_id = pending.turn_thread_id
                    return self._execute_resume_locked(
                        rec, pending, conn, index, get_embedder, model,
                        choice=valid_choice, opts=opts, index_epoch=index_epoch, gate_fn=gate_fn,
                    )
                # 完整问句或带新事项的消息：直接取消旧追问并清理线程，绝不自动生成旧答案
                self._delete_thread_safe(rec.pending.turn_thread_id)
                rec.pending = None
                cancelled_pending = True
            elif clean_pid and not is_new_q:
                # 携带 pending_id 的简短打字回复，但会话已过期或不存在待答追问 → 返回 409，不触发生成
                if session_reset:
                    discard_empty_session = True
                    raise InvalidResumeError("session_not_found", "会话不存在或已过期，请重新提问", status_code=409)
                if session_id is None:
                    discard_empty_session = True
                raise InvalidResumeError("no_pending_clarify", "当前没有待回复的追问，请直接提问", status_code=409)

            # C1 内层固定复用 G1（graph），并将 as_of 固定为会话创建时的基准日
            g1_opts = AskOptions(
                k=opts.k,
                include_private=opts.include_private,
                has_vectors=opts.has_vectors,
                mode=opts.mode,
                use_rewrite=opts.use_rewrite,
                dedupe=opts.dedupe,
                versions=opts.versions,
                as_of=rec.as_of,
                v1=opts.v1,
                v23=opts.v23,
                retry=opts.retry,
                short_retry=opts.short_retry,
                engine="graph",
                condition_align=opts.condition_align,
            )
            prev_turn = rec.turns[-1] if rec.turns else None
            turn_no = rec.next_turn
            thread_id = rec.allocate_thread_id()
            cfg: RunnableConfig = {
                "recursion_limit": C1_RECURSION_LIMIT,
                "callbacks": [],
                "configurable": {
                    "thread_id": thread_id,
                    "conn": conn,
                    "index": index,
                    "get_embedder": get_embedder,
                    "model": model,
                    "opts": g1_opts,
                    "rw": rw,
                    "index_epoch": index_epoch,
                    "enable_clarify": enable_clarify,
                    "gate_fn": gate_fn if gate_fn is not None else self._gate_fn,
                    "turn": turn_no,
                    "prev_standalone": prev_turn.standalone if prev_turn is not None else None,
                    "prev_slots_used": {k: dict(v) for k, v in prev_turn.slots_used.items()} if prev_turn is not None else {},
                },
            }
            init_state: _C1State = {
                "message": clean_msg,
                "slots": {k: dict(v) for k, v in rec.slots.items()},
            }
            out = self._graph.invoke(init_state, config=cfg, durability="exit")

            if "__interrupt__" in out and out["__interrupt__"]:
                intr = out["__interrupt__"][0]
                payload = intr.value if hasattr(intr, "value") else intr
                if not isinstance(payload, dict):
                    raise ChatError("invalid_clarify", "追问载荷格式错误", status_code=500)
                pending = PendingTurn(
                    pending_id=secrets.token_urlsafe(8),
                    turn_thread_id=thread_id,
                    turn=turn_no,
                    message=clean_msg,
                    standalone=str(out.get("standalone") or clean_msg),
                    lang=str(out.get("lang") or question_lang(clean_msg)),
                    slot=str(payload.get("slot") or ""),
                    question=str(payload.get("question") or ""),
                    options=list(payload.get("options") or []),
                    index_epoch=index_epoch,
                    created_at=self._clock(),
                )
                rec.pending = pending
                rec.slots = {k: dict(v) for k, v in (out.get("slots") or rec.slots).items()}
                rec.last_active_at = self._clock()
                keep_thread = True
                return ChatTurnOutput(
                    status="clarify",
                    session_id=rec.session_id,
                    session_reset=session_reset,
                    turn=turn_no,
                    message=clean_msg,
                    standalone=pending.standalone,
                    lang=pending.lang,
                    as_of=rec.as_of,
                    index_epoch=index_epoch,
                    slots={k: dict(v) for k, v in rec.slots.items()},
                    slots_used={k: dict(v) for k, v in (out.get("slots_used") or {}).items()},
                    uses_history=bool(out.get("uses_history", False)),
                    resolution_mode=str(out.get("resolution_mode") or "first_turn"),
                    cancelled_pending=cancelled_pending,
                    triggered_rule=payload.get("rule") or out.get("triggered_rule"),
                    boundary_note=out.get("boundary_note"),
                    calls={"rewrite": int(out.get("calls_rewrite") or 0), "clarify": 0, "generate": 0},
                    pending_id=pending.pending_id,
                    clarify={"slot": pending.slot, "question": pending.question, "options": pending.options},
                )

            return self._finalize_turn(
                rec, out,
                turn_no=turn_no,
                message=clean_msg,
                session_reset=session_reset,
                index_epoch=index_epoch,
                cancelled_pending=cancelled_pending,
                is_resume=False,
            )
        finally:
            if thread_id and not keep_thread:
                self._delete_thread_safe(thread_id)
            rec.lock.release()
            if discard_empty_session:
                self.store.delete(scope, rec.session_id)

    def resume_clarify(
        self,
        conn: psycopg.Connection,
        index: BM25Index,
        get_embedder: Callable[[], Embedder],
        model: str,
        *,
        session_id: str,
        choice: str,
        opts: AskOptions,
        pending_id: str | None = None,
        index_epoch: int = 0,
        gate_fn: GateFn | None = None,
    ) -> ChatTurnOutput:
        """恢复暂停中的追问：严格校验范围、待答问题、索引代数和允许选项；完成后立即删线程。"""
        disable_langsmith()
        scope = scope_for(opts.include_private)
        rec = self.store.acquire_existing(scope, session_id)
        thread_id = ""
        should_delete = False
        try:
            pending, clean_choice = self._validate_pending_for_resume(
                rec, pending_id=pending_id, index_epoch=index_epoch, choice=choice,
            )
            thread_id = pending.turn_thread_id
            should_delete = True
            return self._execute_resume_locked(
                rec, pending, conn, index, get_embedder, model,
                choice=clean_choice, opts=opts, index_epoch=index_epoch, gate_fn=gate_fn,
            )
        finally:
            if thread_id and should_delete:
                self._delete_thread_safe(thread_id)
            rec.lock.release()

    def _execute_resume_locked(
        self,
        rec: SessionRecord,
        pending: PendingTurn,
        conn: psycopg.Connection,
        index: BM25Index,
        get_embedder: Callable[[], Embedder],
        model: str,
        *,
        choice: str,
        opts: AskOptions,
        index_epoch: int,
        gate_fn: GateFn | None,
    ) -> ChatTurnOutput:
        g1_opts = AskOptions(
            k=opts.k,
            include_private=opts.include_private,
            has_vectors=opts.has_vectors,
            mode=opts.mode,
            use_rewrite=opts.use_rewrite,
            dedupe=opts.dedupe,
            versions=opts.versions,
            as_of=rec.as_of,
            v1=opts.v1,
            v23=opts.v23,
            retry=opts.retry,
            short_retry=opts.short_retry,
            engine="graph",
            condition_align=opts.condition_align,
        )
        cfg: RunnableConfig = {
            "recursion_limit": C1_RECURSION_LIMIT,
            "callbacks": [],
            "configurable": {
                "thread_id": pending.turn_thread_id,
                "conn": conn,
                "index": index,
                "get_embedder": get_embedder,
                "model": model,
                "opts": g1_opts,
                "index_epoch": index_epoch,
                "enable_clarify": True,
                "gate_fn": gate_fn if gate_fn is not None else self._gate_fn,
                "turn": pending.turn,
            },
        }
        out = self._graph.invoke(
            Command(resume={"slot": pending.slot, "value": choice}),
            config=cfg,
            durability="exit",
        )
        rec.pending = None
        return self._finalize_turn(
            rec, out,
            turn_no=pending.turn,
            message=pending.message,
            session_reset=False,
            index_epoch=index_epoch,
            cancelled_pending=False,
            is_resume=True,
        )

    def _finalize_turn(
        self,
        rec: SessionRecord,
        out: dict[str, Any],
        *,
        turn_no: int,
        message: str,
        session_reset: bool,
        index_epoch: int,
        cancelled_pending: bool,
        is_resume: bool = False,
    ) -> ChatTurnOutput:
        payload = out.get("answer_payload") or {}
        standalone = str(out.get("standalone") or message)
        lang = str(out.get("lang") or question_lang(message))
        new_slots = {k: dict(v) for k, v in (out.get("slots") or rec.slots).items()}
        used_slots = {k: dict(v) for k, v in (out.get("slots_used") or {}).items()}
        rec.slots = new_slots
        rec.next_turn = max(rec.next_turn, turn_no + 1)
        rec.last_active_at = self._clock()
        rec.append_turn(
            TurnRecord(
                turn=turn_no,
                message=message,
                standalone=standalone,
                lang=lang,
                slots_used=used_slots,
                citations=list(out.get("citations_meta") or []),
                clarify=dict(out["clarify_result"]) if out.get("clarify_result") else None,
            ),
            max_turns=self.store.max_turns,
        )
        return ChatTurnOutput(
            status="completed",
            session_id=rec.session_id,
            session_reset=session_reset,
            turn=turn_no,
            message=message,
            standalone=standalone,
            lang=lang,
            as_of=rec.as_of,
            index_epoch=index_epoch,
            slots={k: dict(v) for k, v in rec.slots.items()},
            slots_used=used_slots,
            uses_history=bool(out.get("uses_history", False)),
            resolution_mode=str(out.get("resolution_mode") or "first_turn"),
            cancelled_pending=cancelled_pending,
            triggered_rule=out.get("triggered_rule"),
            boundary_note=out.get("boundary_note"),
            calls={
                "rewrite": 0 if is_resume else int(out.get("calls_rewrite") or 0),
                "clarify": 0,
                "generate": int(out.get("calls_generate") or 0),
            },
            answer=payload.get("answer", ""),
            found=bool(payload.get("found", False)),
            sources=list(payload.get("sources") or []),
            warnings=list(payload.get("warnings") or []),
            error=payload.get("error"),
            verify=dict(payload.get("verify") or {}),
            rewrite=dict(payload.get("rewrite") or {}),
            timing_ms={
                "retrieve": round(float(out.get("timing_retrieve") or 0.0) * 1000),
                "generate": round(float(out.get("timing_generate") or 0.0) * 1000),
            },
        )
