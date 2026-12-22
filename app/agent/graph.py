"""LangGraph 问答工作流（docs/agent-workflow.md 第 3、8、10 节）。

安全硬约束：
- 本模块在导入 LangGraph 之前以及每次执行图之前，都会强制关闭 LangSmith / LangChain 外部追踪，
  防止工作流状态（可能含非公开文档原文）上报到第三方平台。
- 所有模型调用均继续走 app/llm.py，不引入 LangChain 的 ChatModel 封装，保持白名单、缓存、预算和费用统计一致。

当前包含：
- S2 基线图 G1（answer_graph）：与 app/answer.py 的 answer_verified 逐节点、逐字段等价，默认不开启，
  通过 AskOptions.engine="graph" 启用。
- S4 工具选择图 G2（answer_agent）：接入 need、search_more / read_section / lookup_versions / stop、
  两轮上限、每轮最多两工具、上下文 10 条、每题模型调用 5 次（含改写与格式重试）、第 2 轮 8 秒预算，
  通过 AskOptions.engine="agent" 启用（默认关闭）。
"""
from __future__ import annotations

import os
import time
from dataclasses import asdict
from typing import Any, Callable, TypedDict

_LANGSMITH_DISABLE_VARS = (
    "LANGSMITH_TRACING",
    "LANGSMITH_TRACING_V2",
    "LANGCHAIN_TRACING",
    "LANGCHAIN_TRACING_V2",
)


def disable_langsmith() -> None:
    """强制关闭 LangSmith / LangChain 追踪，避免外部环境变量导致状态外传。"""
    for var in _LANGSMITH_DISABLE_VARS:
        os.environ[var] = "false"


# 必须在导入 langgraph / langchain_core 之前先关掉追踪
disable_langsmith()

from langchain_core.runnables import RunnableConfig  # noqa: E402
from langgraph.graph import END, START, StateGraph  # noqa: E402

from app.agent.tools import (  # noqa: E402
    Call,
    ToolCtx,
    ToolResult,
    read_section,
    search_more,
    seed_used,
    validate_need,
    versions_for,
)
from app.answer import (  # noqa: E402
    MAX_RETRY_CONTEXT,
    RETRY_POLICIES,
    SYSTEM_G2,
    Answer,
    _fix_note,
    _partial_align_note,
    _user_note,
    generate,
    has_key,
    should_retry,
    source_entry,
)
from app.config import settings  # noqa: E402
from app.llm import collect  # noqa: E402
from app.retrieval.hits import Hit  # noqa: E402
from app.retrieval.pipeline import _same  # noqa: E402
from app.retrieval.versioning import target_year  # noqa: E402
from app.verify import Issue, check, check_with_meta  # noqa: E402

RECURSION_LIMIT = 12
G2_RECURSION_LIMIT = 24
G2_MAX_ROUNDS = 2
G2_MAX_TOOLS_PER_ROUND = 2
G2_MAX_CONTEXT = MAX_RETRY_CONTEXT
G2_MAX_LLM_CALLS = 5
G2_ROUND2_TIME_BUDGET = 8.0
_VERSION_TRIGGER_CODES = frozenset({"other_year", "superseded", "parallel", "older_edition", "stale", "upcoming"})


# ---------- S2：LangGraph 基线图 G1（与 answer_verified 等价） ----------

class _G1State(TypedDict, total=False):
    question: str
    hits: list[Hit]
    ctx: list[Hit]
    answer: Answer | None
    keep: list[Hit]
    new_hits: list[Hit]
    issues: list[Issue]
    needs_rewrite: bool
    info: dict[str, Any]
    timing: dict[str, float]
    usage: dict[str, list[dict]]


def _emit(config: RunnableConfig | None, event: dict[str, Any]) -> None:
    if config is None:
        return
    cb = (config.get("configurable") or {}).get("on_event")
    if cb is not None:
        cb(event)


def _run_stage(state: _G1State, name: str, fn: Callable[[], Any]) -> tuple[Any, dict[str, float], dict[str, list[dict]], int]:
    t0 = time.perf_counter()
    with collect() as calls:
        out = fn()
    elapsed = time.perf_counter() - t0
    timing = dict(state.get("timing") or {})
    timing[name] = round(elapsed, 2)
    usage = dict(state.get("usage") or {})
    if calls:
        usage[name] = calls
    return out, timing, usage, round(elapsed * 1000)


def _resolve_extra_note(extra_note: str | Callable[[list[Hit]], str], hits: list[Hit]) -> str:
    return extra_note(hits) if callable(extra_note) else (extra_note or "")


def _g1_generate_1(state: _G1State, config: RunnableConfig) -> dict:
    cfg = config["configurable"]
    v1: bool = cfg["v1"]
    extra_note = _resolve_extra_note(cfg.get("extra_note") or "", state["hits"])
    _emit(config, {"stage": "generate", "status": "start", "round": 1})
    gen_kw = {"extra_note": extra_note} if extra_note else {}
    a, timing, usage, ms = _run_stage(
        state, "generate_1", lambda: generate(state["question"], state["hits"], sufficiency=v1, **gen_kw)
    )
    _emit(config, {"stage": "generate", "status": "done", "round": 1, "sufficiency": a.sufficiency,
                   "found": a.found, "error": bool(a.error), "ms": ms})
    info = dict(state["info"])
    if not a.error and v1:
        info.update(sufficiency=a.sufficiency, missing=a.missing, missing_core=a.missing_core, retrieval_retry=False)
    return {"answer": a, "ctx": state["hits"], "info": info, "timing": timing, "usage": usage}


def _g1_after_generate_1(state: _G1State, config: RunnableConfig) -> str:
    cfg = config["configurable"]
    a: Answer = state["answer"]  # type: ignore[assignment]
    if a.error:
        return "finish"
    if cfg["v1"] and should_retry(a, cfg["retry"]) and cfg["more"] is not None:
        return "retrieve_more"
    if cfg["v23"] and a.found:
        return "check"
    return "finish"


def _g1_retrieve_more(state: _G1State, config: RunnableConfig) -> dict:
    cfg = config["configurable"]
    a: Answer = state["answer"]  # type: ignore[assignment]
    hits = state["hits"]
    keep = [hits[i - 1] for i in a.cited] if a.sufficiency == "partial" else []
    queries = a.missing_queries or a.missing
    more = cfg["more"]
    _emit(config, {"stage": "tools", "status": "start", "round": 1, "tools": ["search_more"]})
    new, timing, usage, ms = _run_stage(
        state, "retrieve_more", lambda: more(queries, MAX_RETRY_CONTEXT - len(keep))
    )
    _emit(config, {"stage": "tools", "status": "done", "round": 1, "tools": ["search_more"],
                   "added": len(new), "ms": ms})
    info = dict(state["info"])
    info.update(retrieval_retry=True, retry_queries=queries, retry_added=len(new))
    return {"keep": keep, "new_hits": new, "info": info, "timing": timing, "usage": usage}


def _g1_after_retrieve_more(state: _G1State, config: RunnableConfig) -> str:
    cfg = config["configurable"]
    if state.get("new_hits"):
        return "generate_2"
    a: Answer = state["answer"]  # type: ignore[assignment]
    if cfg["v23"] and a.found:
        return "check"
    return "finish"


def _g1_generate_2(state: _G1State, config: RunnableConfig) -> dict:
    cfg = config["configurable"]
    a: Answer = state["answer"]  # type: ignore[assignment]
    ctx = state["ctx"]
    merged = list(state.get("keep") or []) + list(state.get("new_hits") or [])
    extra_note = _resolve_extra_note(cfg.get("extra_note") or "", merged)
    gen_kw = {"extra_note": extra_note} if extra_note else {}
    _emit(config, {"stage": "generate", "status": "start", "round": 2})
    b, timing, usage, ms = _run_stage(
        state, "generate_2", lambda: generate(state["question"], merged, sufficiency=True, short=cfg["short_retry"], **gen_kw)
    )
    info = dict(state["info"])
    info["sufficiency_after"] = b.sufficiency
    # 补检索后反而拒答、而第一次有部分回答时，保留第一次的
    used_retry = bool(not b.error and (b.found or not a.found))
    if used_retry:
        a, ctx = b, merged
        info["used_retry"] = True
    _emit(config, {"stage": "generate", "status": "done", "round": 2, "sufficiency": b.sufficiency,
                   "found": b.found, "error": bool(b.error), "used_retry": used_retry, "ms": ms})
    return {"answer": a, "ctx": ctx, "info": info, "timing": timing, "usage": usage}


def _g1_after_generate_2(state: _G1State, config: RunnableConfig) -> str:
    cfg = config["configurable"]
    a: Answer = state["answer"]  # type: ignore[assignment]
    if cfg["v23"] and a.found:
        return "check"
    return "finish"


def _g1_check(state: _G1State, config: RunnableConfig) -> dict:
    a: Answer = state["answer"]  # type: ignore[assignment]
    ctx = state["ctx"]
    use_cond: bool = bool(config["configurable"].get("condition_align", False))
    ctx_srcs = [source_entry(i, h) for i, h in enumerate(ctx, 1)]
    _emit(config, {"stage": "check", "status": "start"})

    def _do_check() -> tuple[list[Issue], list[Issue]]:
        legacy_issues = check(a.raw, ctx_srcs, condition_align=False)
        if not use_cond:
            return legacy_issues, legacy_issues
        all_issues = check(a.raw, ctx_srcs, question=state["question"], condition_align=True)
        return legacy_issues, all_issues

    (legacy_issues, issues), timing, usage, ms = _run_stage(state, "check", _do_check)
    _emit(config, {"stage": "check", "status": "done", "issues": len(issues), "ms": ms})
    info = dict(state["info"])
    info["issues_first"] = [asdict(i) for i in issues]
    # 零新增模型调用：仅当原规则报警时才允许触发 rewrite
    return {"issues": issues, "needs_rewrite": bool(legacy_issues), "info": info, "timing": timing, "usage": usage}


def _g1_after_check(state: _G1State) -> str:
    return "rewrite" if state.get("needs_rewrite") else "check_final"


def _g1_rewrite(state: _G1State, config: RunnableConfig) -> dict:
    cfg = config["configurable"]
    a: Answer = state["answer"]  # type: ignore[assignment]
    issues = state.get("issues") or []
    extra_note = _resolve_extra_note(cfg.get("extra_note") or "", state["ctx"])
    gen_kw = {"extra_note": extra_note} if extra_note else {}
    _emit(config, {"stage": "rewrite", "status": "start"})
    c, timing, usage, ms = _run_stage(
        state,
        "rewrite",
        lambda: generate(
            state["question"], state["ctx"], sufficiency=cfg["v1"],
            feedback=(a.raw, [_fix_note(i) for i in issues]),
            **gen_kw,
        ),
    )
    info = dict(state["info"])
    info["rewritten"] = bool(not c.error and c.found)
    if info["rewritten"]:
        a = c
    _emit(config, {"stage": "rewrite", "status": "done", "rewritten": info["rewritten"], "ms": ms})
    return {"answer": a, "info": info, "timing": timing, "usage": usage}


def _g1_check_final(state: _G1State, config: RunnableConfig) -> dict:
    a: Answer = state["answer"]  # type: ignore[assignment]
    use_cond: bool = bool(config["configurable"].get("condition_align", False))
    (left, align_meta), timing, usage, ms = _run_stage(
        state,
        "check_final",
        lambda: check_with_meta(a.text, a.sources, question=state["question"], condition_align=use_cond),
    )
    info = dict(state["info"])
    info["issues_left"] = [asdict(i) for i in left]
    if align_meta is not None:
        info["condition_align"] = align_meta
    warnings = list(a.warnings) + [_user_note(i) for i in left]
    pnote = _partial_align_note(align_meta)
    if pnote:
        warnings.append(pnote)
    a.warnings = warnings
    _emit(config, {"stage": "check_final", "status": "done", "issues_left": len(left), "ms": ms})
    return {"answer": a, "info": info, "timing": timing, "usage": usage}


def _g1_finish(state: _G1State) -> dict:
    a: Answer = state["answer"]  # type: ignore[assignment]
    info = dict(state["info"])
    info.update(timing=state.get("timing") or {}, usage=state.get("usage") or {})
    a.verify = info
    return {"answer": a, "info": info}


_G1_COMPILED = None


def get_g1_graph():
    """延迟编译一次 G1 基线图，避免每次请求重复构图。"""
    global _G1_COMPILED
    if _G1_COMPILED is None:
        g = StateGraph(_G1State)
        g.add_node("generate_1", _g1_generate_1)
        g.add_node("retrieve_more", _g1_retrieve_more)
        g.add_node("generate_2", _g1_generate_2)
        g.add_node("check", _g1_check)
        g.add_node("rewrite", _g1_rewrite)
        g.add_node("check_final", _g1_check_final)
        g.add_node("finish", _g1_finish)

        g.add_edge(START, "generate_1")
        g.add_conditional_edges(
            "generate_1", _g1_after_generate_1,
            {"retrieve_more": "retrieve_more", "check": "check", "finish": "finish"},
        )
        g.add_conditional_edges(
            "retrieve_more", _g1_after_retrieve_more,
            {"generate_2": "generate_2", "check": "check", "finish": "finish"},
        )
        g.add_conditional_edges(
            "generate_2", _g1_after_generate_2,
            {"check": "check", "finish": "finish"},
        )
        g.add_conditional_edges(
            "check", _g1_after_check,
            {"rewrite": "rewrite", "check_final": "check_final"},
        )
        g.add_edge("rewrite", "check_final")
        g.add_edge("check_final", "finish")
        g.add_edge("finish", END)
        _G1_COMPILED = g.compile()
    return _G1_COMPILED


def answer_graph(
    q: str,
    hits: list[Hit],
    more: Callable[[list[str], int], list[Hit]] | None = None,
    *,
    v1: bool = True,
    v23: bool = True,
    retry: str = "all",
    short_retry: bool = False,
    condition_align: bool | None = None,
    extra_note: str | Callable[[list[Hit]], str] = "",
    on_event: Callable[[dict], None] | None = None,
) -> Answer:
    """S2 基线图 G1 入口：签名和返回值与 app/answer.py 的 answer_verified 一致。"""
    if retry not in RETRY_POLICIES:
        raise ValueError(f"未知的补检索策略：{retry}")
    disable_langsmith()
    init: _G1State = {
        "question": q,
        "hits": hits,
        "ctx": hits,
        "answer": None,
        "keep": [],
        "new_hits": [],
        "issues": [],
        "needs_rewrite": False,
        "info": {
            "v1": v1,
            "v23": v23,
            "retry_policy": retry if v1 else None,
            "short_retry": short_retry if v1 else None,
        },
        "timing": {},
        "usage": {},
    }
    config = {
        "recursion_limit": RECURSION_LIMIT,
        "callbacks": [],
        "configurable": {
            "more": more,
            "v1": v1,
            "v23": v23,
            "retry": retry,
            "short_retry": short_retry,
            "condition_align": settings.verify_condition_align if condition_align is None else condition_align,
            "extra_note": extra_note,
            "on_event": on_event,
        },
    }
    out = get_g1_graph().invoke(init, config=config)
    return out["answer"]


# ---------- S4：工具自主选择图 G2（need + 三个只读工具 + stop + 预算） ----------

class _G2State(TypedDict, total=False):
    question: str
    context: list[Hit]
    best_ctx: list[Hit]
    draft: Answer | None
    best: Answer | None
    degraded: bool
    version_notes: list[str]
    needs_clarification: bool
    used: set[tuple[str, ...]]
    used_tool_types: set[str]
    planned_calls: list[Call]
    fallback_legacy: bool
    section_replacements: list[tuple[Hit, Hit]]
    added_hits: list[Hit]
    added_notes: list[str]
    clarification_added: bool
    round_all_errors: bool
    rounds: int
    llm_calls: int
    started: float
    stop_reason: str
    issues: list[Issue]
    needs_rewrite: bool
    tool_calls: list[dict[str, Any]]
    trace: list[dict[str, Any]]
    info: dict[str, Any]
    timing: dict[str, float]
    usage: dict[str, list[dict]]


def _answer_rank(ans: Answer | None) -> int:
    if ans is None or ans.error:
        return 0
    if not ans.found or ans.sufficiency == "none":
        return 1
    if ans.sufficiency == "partial":
        return 2
    return 3


def _count_llm_calls(calls: list[dict], ans: Answer, hits: list[Hit]) -> int:
    """统计一次 generate 实际消耗的模型调用数（含格式重试与失败尝试）。"""
    if calls:
        return len(calls)
    # 兼容未向 collect() 记账的单测 mock
    if not hits or not has_key("answer"):
        return 0
    return 2 if any("第一次输出格式有误" in w for w in ans.warnings) else 1


def _chunk_set(h: Hit) -> set[str]:
    if h.chunk_ids:
        return set(h.chunk_ids)
    return {h.chunk_id} if h.chunk_id else set()


def _hit_evidence_ref(h: Hit, *, new_chunk_ids: list[str] | None = None) -> dict[str, Any]:
    """记录不带原文的稳定证据标识（doc_id / section_id / chunk_ids），供评测精确归因工具贡献。"""
    cids = list(h.chunk_ids) if h.chunk_ids else ([h.chunk_id] if h.chunk_id else [])
    out: dict[str, Any] = {"doc_id": h.doc_id, "section_id": h.section_id, "chunk_ids": cids}
    if new_chunk_ids is not None:
        out["new_chunk_ids"] = list(new_chunk_ids)
    return out


def _covering_expanded(
    h: Hit,
    by_orig_id: dict[int, Hit],
    exps_by_sec: dict[str, list[Hit]],
) -> Hit | None:
    """判断旧出处 h 是否为扩读原命中，或其 chunk_ids 已被同节扩读结果完整覆盖。"""
    rep = by_orig_id.get(id(h))
    if rep is not None:
        return rep
    if not h.section_id or h.section_id not in exps_by_sec:
        return None
    h_chunks = _chunk_set(h)
    if not h_chunks:
        return None
    for exp in exps_by_sec[h.section_id]:
        if h_chunks <= _chunk_set(exp):
            return exp
    return None


def _apply_section_replacements(
    context: list[Hit],
    replacements: list[tuple[Hit, Hit]],
) -> tuple[list[Hit], dict[int, Hit], dict[str, list[Hit]]]:
    """按 call.hit 原位替换扩读后的正文，仅移除 chunk_ids 已被扩读完整覆盖的同节旧片段；
    未被扩读覆盖的同节片段（如长章节截断后仍独立的第 9 块）原样保留。"""
    if not replacements:
        return list(context), {}, {}
    by_orig_id: dict[int, Hit] = {}
    exps_by_sec: dict[str, list[Hit]] = {}
    for orig, expanded in replacements:
        by_orig_id[id(orig)] = expanded
        if expanded.section_id:
            exps_by_sec.setdefault(expanded.section_id, []).append(expanded)

    out: list[Hit] = []
    placed_exp_ids: set[int] = set()
    for h in context:
        rep = _covering_expanded(h, by_orig_id, exps_by_sec)
        if rep is not None:
            if id(rep) not in placed_exp_ids:
                out.append(rep)
                placed_exp_ids.add(id(rep))
            continue
        out.append(h)
    return out, by_orig_id, exps_by_sec


def _is_duplicate_in_merge(h: Hit, merged: list[Hit]) -> bool:
    """合并上下文去重：同节且有 chunk_ids 时按实际 chunk_ids 覆盖关系判重（保留未覆盖片段，不跨轮误删）。"""
    h_chunks = _chunk_set(h)
    for x in merged:
        if id(h) == id(x):
            return True
        x_chunks = _chunk_set(x)
        if h.section_id and h.section_id == x.section_id and h_chunks and x_chunks:
            if h_chunks <= x_chunks:
                return True
            continue
        if _same(h, x):
            return True
    return False


def _g2_generate(state: _G2State, config: RunnableConfig) -> dict:
    cfg = config["configurable"]
    clock = cfg["clock"]
    v1: bool = cfg["v1"]
    short_retry: bool = cfg["short_retry"]
    max_llm_calls: int = cfg["max_llm_calls"]
    max_rounds: int = cfg["max_rounds"]
    rounds = state.get("rounds", 0)
    llm_calls = state.get("llm_calls", 0)
    remaining = max_llm_calls - llm_calls
    if remaining <= 0:
        trace = list(state.get("trace") or [])
        trace.append({"node": f"generate_{rounds + 1}", "round": rounds, "skipped": True, "reason": "budget"})
        _emit(config, {"stage": "generate", "status": "skipped", "round": rounds + 1, "reason": "budget"})
        out: dict[str, Any] = {"stop_reason": "budget", "trace": trace}
        if state.get("best") is None:
            fallback = Answer(
                "",
                False,
                error="已达到模型调用预算上限，无法继续生成回答",
                sources=[source_entry(i, h) for i, h in enumerate(state["context"], 1)],
            )
            out["draft"] = fallback
            out["best"] = fallback
            out["best_ctx"] = list(state["context"])
        return out

    ctx_hits = state["context"]
    extra_note = "\n\n".join(state.get("version_notes") or [])
    can_request_tools = v1 and rounds < max_rounds
    system_override = SYSTEM_G2 if can_request_tools else None
    use_short = (not can_request_tools) and v1 and short_retry and rounds > 0
    max_fmt_retries = 1 if remaining >= 2 else 0

    stage_name = f"generate_{rounds + 1}"
    _emit(config, {"stage": "generate", "status": "start", "round": rounds + 1})
    t0 = clock()
    with collect() as calls:
        ans = generate(
            state["question"],
            ctx_hits,
            sufficiency=v1,
            short=use_short,
            extra_note=extra_note,
            system_override=system_override,
            max_format_retries=max_fmt_retries,
        )
    elapsed = clock() - t0
    used_now = _count_llm_calls(calls, ans, ctx_hits)
    new_llm_calls = llm_calls + used_now

    timing = dict(state.get("timing") or {})
    timing[stage_name] = round(elapsed, 2)
    usage = dict(state.get("usage") or {})
    if calls:
        usage[stage_name] = calls

    best = state.get("best")
    best_ctx = state.get("best_ctx") or ctx_hits
    info = dict(state["info"])

    degraded = False
    if rounds == 0:
        best, best_ctx = ans, list(ctx_hits)
        if not ans.error and v1:
            info.update(
                sufficiency=ans.sufficiency,
                missing=ans.missing,
                missing_core=ans.missing_core,
                retrieval_retry=False,
            )
    else:
        info["sufficiency_after"] = ans.sufficiency
        # 补查后档位未变差（且未报错）时采纳新回答；变差则保留此前最佳回答并立即停止继续补查（设计稿第 5 节）
        if not ans.error:
            if _answer_rank(ans) >= _answer_rank(best):
                best, best_ctx = ans, list(ctx_hits)
                info["used_retry"] = True
            else:
                degraded = True

    ms = round(elapsed * 1000)
    _emit(config, {
        "stage": "generate",
        "status": "done",
        "round": rounds + 1,
        "sufficiency": ans.sufficiency,
        "found": ans.found,
        "error": bool(ans.error),
        "degraded": degraded,
        "ms": ms,
    })

    trace = list(state.get("trace") or [])
    trace.append({
        "node": stage_name,
        "round": rounds,
        "sufficiency": ans.sufficiency,
        "found": ans.found,
        "llm_calls": used_now,
        "ms": ms,
        "error": bool(ans.error),
        "degraded": degraded,
    })

    return {
        "draft": ans,
        "best": best,
        "best_ctx": best_ctx,
        "degraded": degraded,
        "llm_calls": new_llm_calls,
        "info": info,
        "timing": timing,
        "usage": usage,
        "trace": trace,
    }


def _g2_route(state: _G2State, config: RunnableConfig) -> dict:
    cfg = config["configurable"]
    clock = cfg["clock"]
    v1: bool = cfg["v1"]
    retry: str = cfg["retry"]
    max_rounds: int = cfg["max_rounds"]
    max_llm_calls: int = cfg["max_llm_calls"]
    time_budget: float = cfg["time_budget"]
    base_ctx: ToolCtx = cfg["tool_ctx"]
    legacy_more = cfg["more"]

    draft: Answer = state["draft"]  # type: ignore[assignment]
    rounds = state.get("rounds", 0)
    llm_calls = state.get("llm_calls", 0)
    used = set(state.get("used") or ())
    used_tool_types = set(state.get("used_tool_types") or ())
    context = state["context"]
    trace = list(state.get("trace") or [])

    def stop(reason: str, detail: dict[str, Any] | None = None) -> dict:
        entry: dict[str, Any] = {"node": "route", "round": rounds, "decision": "stop", "stop_reason": reason}
        if detail:
            entry.update(detail)
        trace.append(entry)
        _emit(config, {"stage": "route", "status": "done", "round": rounds, "decision": "stop", "stop_reason": reason})
        return {"planned_calls": [], "fallback_legacy": False, "stop_reason": reason, "trace": trace}

    if state.get("stop_reason") == "budget":
        return stop("budget", {"llm_calls": llm_calls})
    if draft is None or draft.error:
        return stop("error")
    # 设计稿第 5 节第 7 条：补查后充分性档位变差时立即停止，保留此前最佳回答及对应引用进 check/finish
    if state.get("degraded"):
        best = state.get("best")
        return stop("degraded", {
            "prev_sufficiency": best.sufficiency if best is not None else None,
            "new_sufficiency": draft.sufficiency,
        })
    if not v1 or draft.sufficiency == "full":
        return stop("full")
    if rounds >= max_rounds:
        return stop("max_rounds")
    # 8 秒时间预算只决定是否进入第 2 轮（不拦第 1 轮）；同时仅做纯本地校验记录"超时前是否有可执行工具"
    # 与"调用预算是否仍有余量"，不调模型、不改路由决策、不修改 used（供 S5 区分仅受时间拦截 vs 调用预算已耗尽）。
    if rounds >= 1 and (clock() - state["started"]) > time_budget:
        probe_calls, probe_rejected = validate_need(
            draft.need,
            context,
            used,
            fallback_queries=draft.missing_queries or draft.missing,
            max_calls=G2_MAX_TOOLS_PER_ROUND,
        )
        blocked_stop = bool(probe_calls and probe_calls[0].is_stop)
        blocked_valid: list[str] = []
        if not blocked_stop:
            for idx, c in enumerate(probe_calls):
                if c.tool in used_tool_types:
                    probe_rejected.append({
                        "index": idx, "tool": c.tool, "status": "duplicate",
                        "reason": "tool_type_used_in_prev_round",
                    })
                else:
                    blocked_valid.append(c.tool)
        has_call_budget = llm_calls < max_llm_calls
        return stop("time", {
            "elapsed_s": round(clock() - state["started"], 2),
            "has_valid_round2_tools": bool(blocked_valid),
            "has_call_budget": has_call_budget,
            "remaining_llm_calls": max(0, max_llm_calls - llm_calls),
            "would_have_run_round2": bool(blocked_valid) and has_call_budget,
            "blocked_tools": blocked_valid,
            "blocked_stop_tool": blocked_stop,
            "blocked_rejected": probe_rejected,
        })
    if llm_calls >= max_llm_calls:
        return stop("budget", {"llm_calls": llm_calls})

    calls, rejected = validate_need(
        draft.need,
        context,
        used,
        fallback_queries=draft.missing_queries or draft.missing,
        max_calls=G2_MAX_TOOLS_PER_ROUND,
    )

    # 模型明确提出合法 stop：保留停止请求，不走兜底补检索
    if calls and calls[0].is_stop:
        return stop("stop_tool", {"reason": calls[0].reason, "rejected": rejected})

    # 第 2 轮只能使用第 1 轮没用过的工具类型（设计稿第 5 节）
    if rounds >= 1 and calls:
        filtered: list[Call] = []
        for idx, c in enumerate(calls):
            if c.tool in used_tool_types:
                rejected.append({"index": idx, "tool": c.tool, "status": "duplicate",
                                 "reason": "tool_type_used_in_prev_round"})
            else:
                filtered.append(c)
        calls = filtered

    # VERSION_RULES 开着时：问题写明学年或上下文存在版本异常状态时，代码兜底补一次 lookup_versions；
    # VERSION_RULES 关着时绝不自动兜底，只由模型主动请求（设计稿第 4、6 节）。
    auto_version_added = False
    if (
        base_ctx.versions
        and len(calls) < G2_MAX_TOOLS_PER_ROUND
        and not any(c.tool == "lookup_versions" for c in calls)
        and "lookup_versions" not in used_tool_types
    ):
        tgt_year = target_year(state["question"])
        version_hit_idx = next(
            (i for i, h in enumerate(context, 1) if h.doc_id and h.version_code in _VERSION_TRIGGER_CODES),
            None,
        )
        if version_hit_idx is None and tgt_year:
            version_hit_idx = next((i for i, h in enumerate(context, 1) if h.doc_id), None)
        if version_hit_idx is not None:
            vh = context[version_hit_idx - 1]
            vkey = ("lookup_versions", vh.doc_id, tgt_year or "")
            if vkey not in used:
                calls.append(Call(tool="lookup_versions", source=version_hit_idx, hit=vh,
                                  academic_year=tgt_year, key=vkey))
                auto_version_added = True

    if calls:
        trace.append({
            "node": "route",
            "round": rounds,
            "decision": "tools",
            "tools": [c.tool for c in calls],
            "auto_version": auto_version_added,
            "rejected": rejected,
        })
        return {"planned_calls": calls, "fallback_legacy": False, "stop_reason": "", "trace": trace}

    # 无可执行工具：区分"全因重复/类型已用"与"need 缺失/非法需沿用原补检索兜底"
    if rejected and all(r.get("status") == "duplicate" for r in rejected):
        return stop("repeat", {"rejected": rejected})

    if rounds == 0 and should_retry(draft, retry) and legacy_more is not None:
        trace.append({
            "node": "route",
            "round": rounds,
            "decision": "fallback_legacy",
            "rejected": rejected,
        })
        return {"planned_calls": [], "fallback_legacy": True, "stop_reason": "", "trace": trace}

    return stop("no_valid_tool", {"rejected": rejected})


def _g2_after_route(state: _G2State, config: RunnableConfig) -> str:
    if state.get("planned_calls") or state.get("fallback_legacy"):
        return "run_tools"
    cfg = config["configurable"]
    best = state.get("best")
    if cfg["v23"] and best is not None and best.found:
        return "check"
    return "finish"


def _g2_run_tools(state: _G2State, config: RunnableConfig) -> dict:
    cfg = config["configurable"]
    clock = cfg["clock"]
    base_ctx: ToolCtx = cfg["tool_ctx"]
    legacy_more = cfg["more"]
    draft: Answer = state["draft"]  # type: ignore[assignment]
    context = state["context"]
    rounds = state.get("rounds", 0)
    used = set(state.get("used") or ())
    used_tool_types = set(state.get("used_tool_types") or ())
    tool_calls = list(state.get("tool_calls") or [])
    info = dict(state["info"])
    timing = dict(state.get("timing") or {})
    trace = list(state.get("trace") or [])
    existing_notes = set(state.get("version_notes") or ())

    keep_len = len(draft.cited) if draft.sufficiency == "partial" else 0
    dynamic_limit = max(1, G2_MAX_CONTEXT - keep_len)

    section_replacements: list[tuple[Hit, Hit]] = []
    added_hits: list[Hit] = []
    added_notes: list[str] = []
    clarification_added = False
    error_count = 0
    exec_count = 0

    t_round = clock()
    prev_tc_len = len(tool_calls)
    if state.get("fallback_legacy"):
        planned_names = ["search_more"]
    else:
        planned_names = list(dict.fromkeys(c.tool for c in (state.get("planned_calls") or [])))
    _emit(config, {
        "stage": "tools",
        "status": "start",
        "round": rounds + 1,
        "tools": planned_names,
        "fallback": bool(state.get("fallback_legacy")),
    })

    if state.get("fallback_legacy"):
        queries = draft.missing_queries or draft.missing
        t0 = clock()
        try:
            new = legacy_more(queries, G2_MAX_CONTEXT - keep_len)
            ms = round((clock() - t0) * 1000)
            added_hits.extend(new)
            exec_count = 1
            for q in queries:
                used.add(("search_more", " ".join(q.split()).lower()))
            used_tool_types.add("search_more")
            info.update(retrieval_retry=True, retry_queries=queries, retry_added=len(new))
            tool_calls.append({
                "round": rounds + 1,
                "tool": "search_more",
                "args": {"queries": queries, "limit": G2_MAX_CONTEXT - keep_len, "fallback": True},
                "status": "ok" if new else "no_new",
                "accepted": bool(new),
                "added": len(new),
                "added_evidence": [_hit_evidence_ref(h) for h in new],
                "ms": ms,
                "error": None,
            })
        except Exception as exc:  # noqa: BLE001
            ms = round((clock() - t0) * 1000)
            exec_count = 1
            error_count = 1
            err_name = type(exc).__name__
            tool_calls.append({
                "round": rounds + 1,
                "tool": "search_more",
                "args": {"queries": queries, "fallback": True},
                "status": "error",
                "accepted": False,
                "added": 0,
                "ms": ms,
                "error": err_name,
            })
    else:
        tool_ctx = ToolCtx(
            conn=base_ctx.conn,
            index=base_ctx.index,
            get_embedder=base_ctx.get_embedder,
            model=base_ctx.model,
            question=base_ctx.question,
            rewrite=base_ctx.rewrite,
            context=context,
            include_private=base_ctx.include_private,
            has_vectors=base_ctx.has_vectors,
            versions=base_ctx.versions,
            as_of=base_ctx.as_of,
        )
        planned = list(state.get("planned_calls") or [])
        # 同轮多个 search_more 合并为一次调用，避免重复扩池并触发多词配额分配
        sm_calls = [c for c in planned if c.tool == "search_more"]
        other_calls = [c for c in planned if c.tool != "search_more"]

        if sm_calls:
            exec_count += 1
            qs = [c.query for c in sm_calls if c.query]
            res = search_more(tool_ctx, qs, limit=dynamic_limit)
            rec = {
                "round": rounds + 1,
                "tool": "search_more",
                "args": {"queries": qs, "limit": dynamic_limit},
                "status": res.status,
                "accepted": res.status == "ok",
                "added": len(res.hits),
                "added_evidence": [_hit_evidence_ref(h) for h in res.hits],
                "from_base": res.info.get("from_base", 0),
                "from_query": res.info.get("from_query", 0),
                "ms": res.info.get("ms", 0),
                "error": res.error,
            }
            tool_calls.append(rec)
            if res.status == "error":
                error_count += 1
            else:
                for c in sm_calls:
                    used.add(c.key)
                used_tool_types.add("search_more")
                added_hits.extend(res.hits)
                info.update(
                    retrieval_retry=True,
                    retry_queries=list(info.get("retry_queries") or []) + qs,
                    retry_added=int(info.get("retry_added") or 0) + len(res.hits),
                )

        for c in other_calls:
            exec_count += 1
            if c.tool == "read_section" and c.hit is not None:
                res = read_section(tool_ctx, c.hit)
                rs_ev: list[dict[str, Any]] = []
                if res.status == "ok" and res.hits:
                    exp = res.hits[0]
                    orig_chunks = _chunk_set(c.hit)
                    exp_cids = list(exp.chunk_ids) if exp.chunk_ids else ([exp.chunk_id] if exp.chunk_id else [])
                    new_cids = [cid for cid in exp_cids if cid not in orig_chunks]
                    rs_ev.append(_hit_evidence_ref(exp, new_chunk_ids=new_cids))
                tool_calls.append({
                    "round": rounds + 1,
                    "tool": "read_section",
                    "args": c.trace_args(),
                    "status": res.status,
                    "accepted": res.status == "ok",
                    "added": len(res.hits),
                    "added_chunks": res.info.get("added_chunks", 0),
                    "added_evidence": rs_ev,
                    "ms": res.info.get("ms", 0),
                    "error": res.error,
                })
                if res.status == "error":
                    error_count += 1
                else:
                    used.add(c.key)
                    used_tool_types.add("read_section")
                    if res.hits:
                        section_replacements.append((c.hit, res.hits[0]))
            elif c.tool == "lookup_versions" and c.hit is not None:
                res = versions_for(tool_ctx, c.hit, c.academic_year)
                tool_calls.append({
                    "round": rounds + 1,
                    "tool": "lookup_versions",
                    "args": c.trace_args(),
                    "status": res.status,
                    "accepted": res.status == "ok",
                    "added": len(res.hits),
                    "added_evidence": [_hit_evidence_ref(h) for h in res.hits],
                    "has_note": bool(res.note),
                    "needs_clarification": res.needs_clarification,
                    "ms": res.info.get("ms", 0),
                    "error": res.error,
                })
                if res.status == "error":
                    error_count += 1
                else:
                    used.add(c.key)
                    used_tool_types.add("lookup_versions")
                    added_hits.extend(res.hits)
                    if res.note and res.note not in existing_notes and res.note not in added_notes:
                        added_notes.append(res.note)
                    if res.needs_clarification and not state.get("needs_clarification"):
                        clarification_added = True

    round_ms = round((clock() - t_round) * 1000)
    timing[f"tools_{rounds + 1}"] = round(clock() - t_round, 2)
    round_tools = [
        {"tool": tc["tool"], "status": tc["status"], "added": tc["added"], "ms": tc["ms"], "error": tc["error"]}
        for tc in tool_calls[prev_tc_len:]
    ]
    _emit(config, {
        "stage": "tools",
        "status": "done",
        "round": rounds + 1,
        "tools": [tc["tool"] for tc in round_tools],
        "tool_calls": round_tools,
        "added": len(added_hits) + len(section_replacements),
        "added_notes": len(added_notes),
        "errors": error_count,
        "ms": round_ms,
    })
    trace.append({
        "node": f"tools_{rounds + 1}",
        "round": rounds + 1,
        "executed": exec_count,
        "errors": error_count,
        "added_hits": len(added_hits),
        "replaced_sections": len(section_replacements),
        "added_notes": len(added_notes),
        "clarification_added": clarification_added,
        "ms": round_ms,
    })

    return {
        "used": used,
        "used_tool_types": used_tool_types,
        "tool_calls": tool_calls,
        "section_replacements": section_replacements,
        "added_hits": added_hits,
        "added_notes": added_notes,
        "clarification_added": clarification_added,
        "round_all_errors": exec_count > 0 and error_count == exec_count,
        "info": info,
        "timing": timing,
        "trace": trace,
    }


def _g2_merge(state: _G2State, config: RunnableConfig) -> dict:
    draft: Answer = state["draft"]  # type: ignore[assignment]
    old_ctx = state["context"]
    replacements = state.get("section_replacements") or []
    added_hits = state.get("added_hits") or []
    added_notes = state.get("added_notes") or []
    clarification_added = bool(state.get("clarification_added"))
    rounds = state.get("rounds", 0)
    trace = list(state.get("trace") or [])

    has_new_info = bool(replacements or added_hits or added_notes or clarification_added)
    if not has_new_info:
        reason = "error" if state.get("round_all_errors") else "no_new"
        trace.append({"node": "merge", "round": rounds + 1, "has_new": False, "stop_reason": reason})
        _emit(config, {"stage": "route", "status": "done", "round": rounds + 1, "decision": "stop", "stop_reason": reason})
        return {"stop_reason": reason, "trace": trace}

    # 1. 按 call.hit 原位替换扩读后的段落，仅移除 chunk_ids 已被扩读完整覆盖的同节旧片段
    updated_old, by_orig_id, exps_by_sec = _apply_section_replacements(old_ctx, replacements)
    expanded_hits = [exp for _, exp in replacements]

    # 2. 组装下一轮上下文（<= G2_MAX_CONTEXT）：保留已引用 → 扩读/新资料 → 其余旧资料
    merged: list[Hit] = []

    def push(h: Hit) -> None:
        if len(merged) >= G2_MAX_CONTEXT:
            return
        if _is_duplicate_in_merge(h, merged):
            return
        merged.append(h)

    if state.get("fallback_legacy"):
        # 兜底回退原 retrieve_more：完全沿用 keep + new 语义（partial 保引用，none 用新结果）
        keep = [old_ctx[i - 1] for i in draft.cited if 1 <= i <= len(old_ctx)] if draft.sufficiency == "partial" else []
        for h in keep:
            push(h)
        for h in added_hits:
            push(h)
    else:
        cited_hits: list[Hit] = []
        if draft.sufficiency == "partial":
            for i in draft.cited:
                if 1 <= i <= len(old_ctx):
                    orig = old_ctx[i - 1]
                    rep = _covering_expanded(orig, by_orig_id, exps_by_sec)
                    cited_hits.append(rep if rep is not None else orig)
        for h in cited_hits:
            push(h)
        for h in expanded_hits:
            push(h)
        for h in added_hits:
            push(h)
        for h in updated_old:
            push(h)

    version_notes = list(state.get("version_notes") or []) + list(added_notes)
    needs_clar = bool(state.get("needs_clarification")) or clarification_added
    trace.append({
        "node": "merge",
        "round": rounds + 1,
        "has_new": True,
        "context_len": len(merged),
        "version_notes": len(version_notes),
        "needs_clarification": needs_clar,
    })

    return {
        "context": merged,
        "version_notes": version_notes,
        "needs_clarification": needs_clar,
        "rounds": rounds + 1,
        "stop_reason": "",
        "trace": trace,
    }


def _g2_after_merge(state: _G2State, config: RunnableConfig) -> str:
    if not state.get("stop_reason"):
        return "generate"
    cfg = config["configurable"]
    best = state.get("best")
    if cfg["v23"] and best is not None and best.found:
        return "check"
    return "finish"


def _g2_check(state: _G2State, config: RunnableConfig) -> dict:
    clock = config["configurable"]["clock"]
    use_cond: bool = bool(config["configurable"].get("condition_align", False))
    best: Answer = state["best"]  # type: ignore[assignment]
    best_ctx = state["best_ctx"]
    ctx_srcs = [source_entry(i, h) for i, h in enumerate(best_ctx, 1)]
    _emit(config, {"stage": "check", "status": "start"})
    t0 = clock()
    legacy_issues = check(best.raw, ctx_srcs, condition_align=False)
    issues = (
        check(best.raw, ctx_srcs, question=state["question"], condition_align=True)
        if use_cond
        else legacy_issues
    )
    elapsed = clock() - t0
    ms = round(elapsed * 1000)
    _emit(config, {"stage": "check", "status": "done", "issues": len(issues), "ms": ms})
    timing = dict(state.get("timing") or {})
    timing["check"] = round(elapsed, 2)
    info = dict(state["info"])
    info["issues_first"] = [asdict(i) for i in issues]
    trace = list(state.get("trace") or [])
    trace.append({"node": "check", "issues": len(issues), "ms": ms})
    # 零新增模型调用：仅当原规则报警时才允许触发 rewrite
    return {
        "issues": issues,
        "needs_rewrite": bool(legacy_issues),
        "info": info,
        "timing": timing,
        "trace": trace,
    }


def _g2_after_check(state: _G2State, config: RunnableConfig) -> str:
    if not state.get("needs_rewrite"):
        return "check_final"
    max_llm_calls: int = config["configurable"]["max_llm_calls"]
    if state.get("llm_calls", 0) >= max_llm_calls:
        return "budget_skip_rewrite"
    return "rewrite"


def _g2_budget_skip_rewrite(state: _G2State, config: RunnableConfig) -> dict:
    trace = list(state.get("trace") or [])
    trace.append({"node": "rewrite", "skipped": True, "reason": "budget"})
    _emit(config, {"stage": "rewrite", "status": "skipped", "reason": "budget"})
    return {"stop_reason": "budget", "trace": trace}


def _g2_rewrite(state: _G2State, config: RunnableConfig) -> dict:
    cfg = config["configurable"]
    clock = cfg["clock"]
    v1: bool = cfg["v1"]
    max_llm_calls: int = cfg["max_llm_calls"]
    llm_calls = state.get("llm_calls", 0)
    remaining = max_llm_calls - llm_calls
    max_fmt_retries = 1 if remaining >= 2 else 0

    best: Answer = state["best"]  # type: ignore[assignment]
    best_ctx = state["best_ctx"]
    issues = state.get("issues") or []
    extra_note = "\n\n".join(state.get("version_notes") or [])

    _emit(config, {"stage": "rewrite", "status": "start"})
    t0 = clock()
    with collect() as calls:
        c = generate(
            state["question"],
            best_ctx,
            sufficiency=v1,
            feedback=(best.raw, [_fix_note(i) for i in issues]),
            extra_note=extra_note,
            max_format_retries=max_fmt_retries,
        )
    elapsed = clock() - t0
    used_now = _count_llm_calls(calls, c, best_ctx)

    timing = dict(state.get("timing") or {})
    timing["rewrite"] = round(elapsed, 2)
    usage = dict(state.get("usage") or {})
    if calls:
        usage["rewrite"] = calls
    info = dict(state["info"])
    info["rewritten"] = bool(not c.error and c.found)
    if info["rewritten"]:
        best = c
    ms = round(elapsed * 1000)
    _emit(config, {"stage": "rewrite", "status": "done", "rewritten": info["rewritten"], "ms": ms})
    trace = list(state.get("trace") or [])
    trace.append({"node": "rewrite", "rewritten": info["rewritten"], "llm_calls": used_now, "ms": ms})
    return {
        "best": best,
        "llm_calls": llm_calls + used_now,
        "info": info,
        "timing": timing,
        "usage": usage,
        "trace": trace,
    }


def _g2_check_final(state: _G2State, config: RunnableConfig) -> dict:
    clock = config["configurable"]["clock"]
    use_cond: bool = bool(config["configurable"].get("condition_align", False))
    best: Answer = state["best"]  # type: ignore[assignment]
    t0 = clock()
    left, align_meta = check_with_meta(best.text, best.sources, question=state["question"], condition_align=use_cond)
    elapsed = clock() - t0
    ms = round(elapsed * 1000)
    _emit(config, {"stage": "check_final", "status": "done", "issues_left": len(left), "ms": ms})
    timing = dict(state.get("timing") or {})
    timing["check_final"] = round(elapsed, 2)
    info = dict(state["info"])
    info["issues_left"] = [asdict(i) for i in left]
    if align_meta is not None:
        info["condition_align"] = align_meta
    warnings = list(best.warnings) + [_user_note(i) for i in left]
    pnote = _partial_align_note(align_meta)
    if pnote:
        warnings.append(pnote)
    best.warnings = warnings
    trace = list(state.get("trace") or [])
    trace.append({"node": "check_final", "issues_left": len(left), "ms": ms})
    return {"best": best, "info": info, "timing": timing, "trace": trace}


def _g2_finish(state: _G2State) -> dict:
    best: Answer = state["best"]  # type: ignore[assignment]
    info = dict(state["info"])
    info.update(
        engine="agent",
        rounds=state.get("rounds", 0),
        llm_calls=state.get("llm_calls", 0),
        stop_reason=state.get("stop_reason") or "full",
        needs_clarification=bool(state.get("needs_clarification")),
        tool_calls=state.get("tool_calls") or [],
        version_notes=state.get("version_notes") or [],
        trace=state.get("trace") or [],
        timing=state.get("timing") or {},
        usage=state.get("usage") or {},
    )
    best.verify = info
    return {"best": best, "info": info}


_G2_COMPILED = None


def get_g2_graph():
    """延迟编译一次 S4 工具选择图 G2。"""
    global _G2_COMPILED
    if _G2_COMPILED is None:
        g = StateGraph(_G2State)
        g.add_node("generate", _g2_generate)
        g.add_node("route", _g2_route)
        g.add_node("run_tools", _g2_run_tools)
        g.add_node("merge", _g2_merge)
        g.add_node("check", _g2_check)
        g.add_node("budget_skip_rewrite", _g2_budget_skip_rewrite)
        g.add_node("rewrite", _g2_rewrite)
        g.add_node("check_final", _g2_check_final)
        g.add_node("finish", _g2_finish)

        g.add_edge(START, "generate")
        g.add_edge("generate", "route")
        g.add_conditional_edges(
            "route", _g2_after_route,
            {"run_tools": "run_tools", "check": "check", "finish": "finish"},
        )
        g.add_edge("run_tools", "merge")
        g.add_conditional_edges(
            "merge", _g2_after_merge,
            {"generate": "generate", "check": "check", "finish": "finish"},
        )
        g.add_conditional_edges(
            "check", _g2_after_check,
            {"rewrite": "rewrite", "budget_skip_rewrite": "budget_skip_rewrite", "check_final": "check_final"},
        )
        g.add_edge("budget_skip_rewrite", "check_final")
        g.add_edge("rewrite", "check_final")
        g.add_edge("check_final", "finish")
        g.add_edge("finish", END)
        _G2_COMPILED = g.compile()
    return _G2_COMPILED


def answer_agent(
    q: str,
    hits: list[Hit],
    tool_ctx: ToolCtx,
    more: Callable[[list[str], int], list[Hit]] | None = None,
    *,
    v1: bool = True,
    v23: bool = True,
    retry: str = "all",
    short_retry: bool = True,
    condition_align: bool | None = None,
    function_calling: bool | None = None,
    initial_llm_calls: int = 0,
    started: float | None = None,
    max_rounds: int = G2_MAX_ROUNDS,
    max_llm_calls: int = G2_MAX_LLM_CALLS,
    time_budget: float = G2_ROUND2_TIME_BUDGET,
    clock: Callable[[], float] | None = None,
    on_event: Callable[[dict], None] | None = None,
) -> Answer:
    """S4 工具自主选择图 G2 入口：仅在 engine='agent' 时启用，预算规则仅对 G2 生效。

    function_calling=True（或 settings.agent_function_calling=True）时走标准 Function Calling 协议路径；
    默认 False 保持现有结构化 JSON 工具选择路径不变。
    """
    if retry not in RETRY_POLICIES:
        raise ValueError(f"未知的补检索策略：{retry}")
    disable_langsmith()
    use_fc = settings.agent_function_calling if function_calling is None else function_calling
    if use_fc:
        from app.agent.fc import answer_agent_fc
        return answer_agent_fc(
            q,
            hits,
            tool_ctx,
            v1=v1,
            v23=v23,
            condition_align=condition_align,
            initial_llm_calls=initial_llm_calls,
            started=started,
            max_rounds=max_rounds,
            max_tools_per_round=G2_MAX_TOOLS_PER_ROUND,
            max_context=G2_MAX_CONTEXT,
            max_llm_calls=max_llm_calls,
            time_budget=time_budget,
            clock=clock,
            on_event=on_event,
        )
    _clock = time.perf_counter if clock is None else clock
    init: _G2State = {
        "question": q,
        "context": list(hits),
        "best_ctx": list(hits),
        "draft": None,
        "best": None,
        "degraded": False,
        "version_notes": [],
        "needs_clarification": False,
        "used": seed_used(tool_ctx.rewrite),
        "used_tool_types": set(),
        "planned_calls": [],
        "fallback_legacy": False,
        "section_replacements": [],
        "added_hits": [],
        "added_notes": [],
        "clarification_added": False,
        "round_all_errors": False,
        "rounds": 0,
        "llm_calls": max(0, initial_llm_calls),
        "started": _clock() if started is None else started,
        "stop_reason": "",
        "issues": [],
        "needs_rewrite": False,
        "tool_calls": [],
        "trace": [],
        "info": {
            "v1": v1,
            "v23": v23,
            "retry_policy": retry if v1 else None,
            "short_retry": short_retry if v1 else None,
        },
        "timing": {},
        "usage": {},
    }
    config = {
        "recursion_limit": G2_RECURSION_LIMIT,
        "callbacks": [],
        "configurable": {
            "tool_ctx": tool_ctx,
            "more": more,
            "v1": v1,
            "v23": v23,
            "retry": retry,
            "short_retry": short_retry,
            "condition_align": settings.verify_condition_align if condition_align is None else condition_align,
            "max_rounds": max_rounds,
            "max_llm_calls": max_llm_calls,
            "time_budget": time_budget,
            "clock": _clock,
            "on_event": on_event,
        },
    }
    out = get_g2_graph().invoke(init, config=config)
    return out["best"]
