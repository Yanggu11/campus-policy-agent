"""S5 正式对照统一统计与判定（docs/agent-workflow.md 第 9 节）：纯离线分析，不调模型、不花费用。

核心保障：
1. 判定前置校验（可比性与完整性）：正式采用判定前强制核对题集、引擎、模型配置、版本开关、as_of、
   改写摘要（rewrite_digest）、首轮有序块摘要（first_hits_sha256 / first_hits_meta）、关键指标完整性、
   生成报错与评判失败、延迟有效性及口径一致性、版本专项完整性。任一关键项缺失或不可比时仍输出完整诊断，
   但 verdict 固定为 INCONCLUSIVE（review_required=True），绝不自动通过 ADOPT_G2。
2. 精确证据与工具贡献归因：按轮次、工具、稳定证据标识（doc_id / section_id / chunk_ids / new_chunk_ids）
   区分首轮已有资料与工具新增资料、区分同文档不同章节、识别同 citation 扩读新增内容，并只归功于真正提供
   该新增块的 (round, tool)；存量日志缺少结构化标识无法判定时标记 unknown，绝不虚构归因。
3. 统一四层补查漏斗与设计稿第 9 节无效补查口径，并把跨组要点改善与工具实际引用贡献分开统计。
4. 8 秒超时探针严格区分「仅因时间拦截的有效第 2 轮」与「调用预算也已耗尽 / 本就无可执行工具」。

用法：
  uv run python -m evals.compare_agent <b0.json> <g2.json> [--b0-ver <b0_ver.json> --g2-ver <g2_ver.json>] [--out <report.json>]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from evals.common import has_evidence, load, refuse_kind

_SUFF_RANK = {"none": 1, "partial": 2, "full": 3}
_REQUIRED_CORE_METRICS = (
    "false_refusal_rate",
    "miss_refusal_rate",
    "point_coverage",
    "citation_precision",
    "ungrounded_claim_rate",
    "llm_calls_mean",
    "latency_p95",
)


def _suff_rank(s: str | None) -> int:
    return _SUFF_RANK.get(s or "", 0)


def _is_g2_row(row: dict) -> bool:
    v = row.get("verify") or {}
    return v.get("engine") == "agent" or "tool_calls" in v or "stop_reason" in v


def _tool_label(tc: dict) -> str:
    tn = tc.get("tool") or "unknown"
    return f"{tn}(fallback)" if (tc.get("args") or {}).get("fallback") else tn


def _has_exact_evidence_ids(row: dict, is_g2: bool) -> bool:
    """判断是否具备足以做精确 chunk/section 级归因的结构化元数据。"""
    if "first_hits_meta" not in row:
        return False
    sources = row.get("sources") or []
    if any(isinstance(s, dict) and not (s.get("chunk_ids") or s.get("section_id")) for s in sources):
        return False
    if is_g2:
        tcalls = (row.get("verify") or {}).get("tool_calls") or []
        for tc in tcalls:
            if tc.get("status") == "ok" and (tc.get("added") or 0) > 0 and "added_evidence" not in tc:
                return False
    return True


def _match_source_to_tool_call(src: dict, new_chunks: set[str], tc: dict) -> bool:
    """判断引用来源 src 的新增块 new_chunks 是否确实来自工具调用 tc 的 added_evidence。"""
    s_doc = src.get("doc_id") or ""
    s_sec = src.get("section_id") or ""
    is_read_section = tc.get("tool") == "read_section"
    for ev in (tc.get("added_evidence") or []):
        ev_doc = ev.get("doc_id") or ""
        ev_sec = ev.get("section_id") or ""
        if s_sec and ev_sec:
            if s_sec != ev_sec:
                continue
        elif s_doc and ev_doc and s_doc != ev_doc:
            continue

        if is_read_section:
            ev_new = set(ev.get("new_chunk_ids") or [])
            if ev_new and bool(ev_new & new_chunks):
                return True
        else:
            ev_chunks = set(ev.get("chunk_ids") or [])
            if ev_chunks and bool(ev_chunks & new_chunks):
                return True
            if not ev_chunks and not new_chunks and s_sec and ev_sec and s_sec == ev_sec:
                return True
    return False


def analyze_retry_item(row: dict) -> dict[str, Any]:
    """统一口径分析单题的补查/工具漏斗、按 (round, tool) 精确归因与无效补查。

    - 若具备 first_hits_meta + source.chunk_ids/section_id + tool_calls.added_evidence，走 exact 归因；
    - 否则在信息不足以区分（如旧日志含无 added_evidence 的 read_section 或多工具并发）时标记 unknown，绝不虚构。
    """
    v = row.get("verify") or {}
    is_g2 = _is_g2_row(row)
    sources = [s for s in (row.get("sources") or []) if isinstance(s, dict)]
    s1 = v.get("sufficiency")
    s_after = v.get("sufficiency_after")
    suff_improved = bool(s_after and _suff_rank(s_after) > _suff_rank(s1))

    if is_g2:
        tcalls = v.get("tool_calls") or []
        did_retry = bool(tcalls)
        tool_executed = any(tc.get("status") != "error" for tc in tcalls)
        added_hits = sum(int(tc.get("added") or 0) for tc in tcalls if tc.get("status") == "ok")
        added_notes = len(v.get("version_notes") or [])
        clar = bool(v.get("needs_clarification"))
        added_new_info = bool(added_hits > 0 or added_notes > 0 or clar)
    else:
        tcalls = []
        did_retry = bool(v.get("retrieval_retry"))
        tool_executed = did_retry
        added_hits = int(v.get("retry_added") or 0) if did_retry else 0
        added_notes = 0
        clar = False
        added_new_info = added_hits > 0

    if not did_retry:
        return {
            "did_retry": False,
            "tool_executed": False,
            "added_new_info": False,
            "added_hits": 0,
            "added_notes": 0,
            "attribution_status": "exact",
            "new_cited_count": 0,
            "new_evidence_cited": False,
            "attributed_tools": [],
            "tool_attribution_unknown": False,
            "suff_first": s1,
            "suff_after": s_after,
            "suff_improved": False,
            "ineffective_retry": False,
        }

    # --- 路径 A：具备完整结构化证据标识（doc_id / section_id / chunk_ids / added_evidence）---
    if _has_exact_evidence_ids(row, is_g2):
        r1_meta = row.get("first_hits_meta") or []
        r1_chunks: set[str] = set()
        r1_sections: set[str] = set()
        for h in r1_meta:
            r1_chunks.update(h.get("chunk_ids") or [])
            if h.get("section_id"):
                r1_sections.add(h["section_id"])

        new_cited_count = 0
        attributed_tools: list[dict[str, Any]] = []
        seen_attr: set[tuple[int, str]] = set()
        unattributed_new = False

        for src in sources:
            s_chunks = set(src.get("chunk_ids") or [])
            s_sec = src.get("section_id") or ""
            # 1. 若引用的 chunk_ids 全部已在首轮出现，则属于首轮已有资料，绝不记为工具新增
            if s_chunks:
                new_chunks = s_chunks - r1_chunks
                if not new_chunks:
                    continue
            else:
                if s_sec and s_sec in r1_sections:
                    continue
                new_chunks = set()

            new_cited_count += 1
            if not is_g2:
                key = (1, "retrieve_more")
                if key not in seen_attr:
                    seen_attr.add(key)
                    attributed_tools.append({"round": 1, "tool": "retrieve_more"})
                continue

            # 2. 按轮次与工具顺序，仅归功于实际产出了这些 new_chunks 的具体工具调用
            matched_any = False
            for tc in tcalls:
                if tc.get("status") != "ok" or not tc.get("added_evidence"):
                    continue
                if _match_source_to_tool_call(src, new_chunks, tc):
                    matched_any = True
                    key = (int(tc.get("round") or 1), _tool_label(tc))
                    if key not in seen_attr:
                        seen_attr.add(key)
                        attributed_tools.append({"round": key[0], "tool": key[1]})
            if not matched_any:
                unattributed_new = True

        new_evidence_cited = new_cited_count > 0
        status = "unknown" if unattributed_new else "exact"
        ineffective_retry: bool | None = bool(did_retry and (not suff_improved) and (not new_evidence_cited))
        return {
            "did_retry": True,
            "tool_executed": tool_executed,
            "added_new_info": added_new_info,
            "added_hits": added_hits,
            "added_notes": added_notes,
            "attribution_status": status,
            "new_cited_count": new_cited_count,
            "new_evidence_cited": new_evidence_cited,
            "attributed_tools": attributed_tools,
            "tool_attribution_unknown": unattributed_new,
            "suff_first": s1,
            "suff_after": s_after,
            "suff_improved": suff_improved,
            "ineffective_retry": ineffective_retry,
        }

    # --- 路径 B：存量旧日志缺少结构化标识 —— 仅在无歧义时用 citation 判，有歧义一律标 unknown ---
    first_cits = set(row.get("retrieved") or [])
    cited_cits = [s.get("citation") for s in sources if s.get("citation")]
    new_cits = [c for c in cited_cits if c not in first_cits]

    if not is_g2:
        new_cited = bool(new_cits)
        return {
            "did_retry": True,
            "tool_executed": tool_executed,
            "added_new_info": added_new_info,
            "added_hits": added_hits,
            "added_notes": 0,
            "attribution_status": "citation_only",
            "new_cited_count": len(new_cits),
            "new_evidence_cited": new_cited,
            "attributed_tools": [{"round": 1, "tool": "retrieve_more"}] if new_cited else [],
            "tool_attribution_unknown": False,
            "suff_first": s1,
            "suff_after": s_after,
            "suff_improved": suff_improved,
            "ineffective_retry": bool((not suff_improved) and (not new_cited)),
        }

    ok_hit_calls = [tc for tc in tcalls if tc.get("status") == "ok" and (tc.get("added") or 0) > 0]
    has_untracked_read_section = any(tc.get("tool") == "read_section" for tc in ok_hit_calls)

    # 旧日志中 read_section 成功但无 added_evidence：无法区分同 citation 扩读或同文档不同节 → 必须标 unknown
    if has_untracked_read_section:
        return {
            "did_retry": True,
            "tool_executed": tool_executed,
            "added_new_info": added_new_info,
            "added_hits": added_hits,
            "added_notes": added_notes,
            "attribution_status": "unknown",
            "new_cited_count": None,
            "new_evidence_cited": None,
            "attributed_tools": [],
            "tool_attribution_unknown": True,
            "suff_first": s1,
            "suff_after": s_after,
            "suff_improved": suff_improved,
            "ineffective_retry": None,
        }

    # 无 read_section 时，citation 不在首轮中可确定有新引用；但若多个工具返回了新增出处，无法按工具归因
    new_cited = bool(new_cits)
    if len(ok_hit_calls) > 1 and new_cited:
        return {
            "did_retry": True,
            "tool_executed": tool_executed,
            "added_new_info": added_new_info,
            "added_hits": added_hits,
            "added_notes": added_notes,
            "attribution_status": "unknown",
            "new_cited_count": len(new_cits),
            "new_evidence_cited": True,
            "attributed_tools": [],
            "tool_attribution_unknown": True,
            "suff_first": s1,
            "suff_after": s_after,
            "suff_improved": suff_improved,
            "ineffective_retry": False,
        }

    attr = (
        [{"round": int(ok_hit_calls[0].get("round") or 1), "tool": _tool_label(ok_hit_calls[0])}]
        if (new_cited and len(ok_hit_calls) == 1)
        else []
    )
    return {
        "did_retry": True,
        "tool_executed": tool_executed,
        "added_new_info": added_new_info,
        "added_hits": added_hits,
        "added_notes": added_notes,
        "attribution_status": "citation_only",
        "new_cited_count": len(new_cits),
        "new_evidence_cited": new_cited,
        "attributed_tools": attr,
        "tool_attribution_unknown": False,
        "suff_first": s1,
        "suff_after": s_after,
        "suff_improved": suff_improved,
        "ineffective_retry": bool((not suff_improved) and (not new_cited)),
    }


def _call_audit(rows: dict[str, dict]) -> dict[str, Any]:
    """核对实际模型调用数（usage_* 中真实调用 vs 本地缓存命中）与 row.llm_calls / verify.llm_calls。"""
    total_row_calls = 0
    max_row_calls = 0
    over_5: list[str] = []
    mismatched_verify: list[str] = []
    real_by_role: Counter[str] = Counter()
    cached_by_role: Counter[str] = Counter()
    failed_by_role: Counter[str] = Counter()

    for qid, r in rows.items():
        c = int(r.get("llm_calls") or 0)
        total_row_calls += c
        if c > max_row_calls:
            max_row_calls = c
        if c > 5:
            over_5.append(qid)
        v = r.get("verify") or {}
        if "llm_calls" in v and int(v["llm_calls"]) != c:
            mismatched_verify.append(qid)
        for key, default_role in (("usage_rewrite", "rewrite"), ("usage_answer", "answer"), ("usage_judge", "judge")):
            for e in (r.get(key) or []):
                role = e.get("role", default_role)
                if e.get("cached"):
                    cached_by_role[role] += 1
                else:
                    real_by_role[role] += 1
                    if "error" in e:
                        failed_by_role[role] += 1

    n = len(rows)
    return {
        "n_items": n,
        "llm_calls_mean": round(total_row_calls / n, 2) if n else 0.0,
        "llm_calls_max": max_row_calls,
        "llm_calls_over_5": over_5,
        "verify_calls_mismatched": mismatched_verify,
        "real_calls_by_role": dict(real_by_role),
        "cached_calls_by_role": dict(cached_by_role),
        "failed_calls_by_role": dict(failed_by_role),
    }


def _funnel_summary(rows: dict[str, dict]) -> dict[str, Any]:
    per = {qid: analyze_retry_item(r) for qid, r in rows.items()}
    retried = [qid for qid, x in per.items() if x["did_retry"]]
    executed = [qid for qid, x in per.items() if x["tool_executed"]]
    added = [qid for qid, x in per.items() if x["added_new_info"]]
    cited = [qid for qid, x in per.items() if x["did_retry"] and x["new_evidence_cited"] is True]
    unknown = [qid for qid, x in per.items() if x["attribution_status"] == "unknown"]
    suff_up = [qid for qid, x in per.items() if x["did_retry"] and x["suff_improved"]]
    ineff = [qid for qid, x in per.items() if x["ineffective_retry"] is True]
    ineff_unknown = [qid for qid, x in per.items() if x["ineffective_retry"] is None]
    n = len(rows)
    return {
        "retried_count": len(retried),
        "retry_rate": round(len(retried) / n, 4) if n else 0.0,
        "L1_tool_executed_count": len(executed),
        "L2_added_new_info_count": len(added),
        "L3_new_evidence_cited_count": len(cited),
        "attribution_unknown_count": len(unknown),
        "attribution_unknown_ids": sorted(unknown),
        "effective_tool_rate": round(len(cited) / len(retried), 4) if retried else None,
        "suff_improved_count": len(suff_up),
        "ineffective_retry_count": len(ineff),
        "ineffective_retry_ids": sorted(ineff),
        "ineffective_retry_unknown_ids": sorted(ineff_unknown),
        "per_item": per,
    }


def _agent_behavior(
    rows: dict[str, dict],
    funnel_per: dict[str, dict[str, Any]],
    meta: dict[str, dict],
    b0_scores: dict[str, dict],
    g2_scores: dict[str, dict],
) -> dict[str, Any]:
    """汇总 G2 专属行为：工具分布、精确归因、停止原因、超时探针（区分调用预算）、第 2 轮贡献。"""
    suff_first: Counter[str] = Counter()
    stop_reasons: Counter[str] = Counter()
    rounds_dist: Counter[int] = Counter()
    tool_requested: Counter[str] = Counter()
    tool_executed: Counter[str] = Counter()
    tool_ok: Counter[str] = Counter()
    tool_no_new: Counter[str] = Counter()
    tool_error: Counter[str] = Counter()
    tool_cited_items: dict[str, list[str]] = {}
    tool_cited_by_round: dict[str, list[str]] = {}
    tool_attr_unknown_ids: list[str] = []
    rejected_reasons: Counter[str] = Counter()
    fallback_count = 0

    time_blocked_items: list[dict[str, Any]] = []
    budget_blocked_ids: list[str] = []
    round2_items: list[dict[str, Any]] = []
    answerable_stopped_ids: list[str] = []
    unanswerable_stopped_ids: list[str] = []

    for qid, r in rows.items():
        v = r.get("verify") or {}
        m = meta.get(qid) or {}
        ri = funnel_per[qid]
        suff_first[str(v.get("sufficiency"))] += 1
        sr = v.get("stop_reason") or ""
        stop_reasons[sr] += 1
        rds = int(v.get("rounds") or 0)
        rounds_dist[rds] += 1

        if sr == "stop_tool":
            if m.get("answerable"):
                answerable_stopped_ids.append(qid)
            else:
                unanswerable_stopped_ids.append(qid)
        if sr == "budget":
            budget_blocked_ids.append(qid)

        for t in (v.get("trace") or []):
            if t.get("node") != "route":
                continue
            if t.get("decision") == "fallback_legacy":
                fallback_count += 1
            for tn in (t.get("tools") or []):
                tool_requested[tn] += 1
            if t.get("stop_reason") == "stop_tool":
                tool_requested["stop"] += 1
            for rej in (t.get("rejected") or []):
                rejected_reasons[f"{rej.get('tool')}:{rej.get('reason')}"] += 1
            if t.get("stop_reason") == "time":
                time_blocked_items.append({
                    "id": qid,
                    "elapsed_s": t.get("elapsed_s"),
                    "has_valid_round2_tools": t.get("has_valid_round2_tools"),
                    "has_call_budget": t.get("has_call_budget"),
                    "remaining_llm_calls": t.get("remaining_llm_calls"),
                    "would_have_run_round2": t.get("would_have_run_round2"),
                    "blocked_tools": t.get("blocked_tools"),
                    "blocked_stop_tool": t.get("blocked_stop_tool"),
                    "blocked_rejected": t.get("blocked_rejected"),
                })

        tcalls = v.get("tool_calls") or []
        for tc in tcalls:
            label = _tool_label(tc)
            tool_executed[label] += 1
            st = tc.get("status")
            if st == "ok":
                tool_ok[label] += 1
            elif st == "no_new":
                tool_no_new[label] += 1
            elif st == "error":
                tool_error[label] += 1

        # 精确归因：仅统计 ri["attributed_tools"] 中真正贡献了被引用新块的 (round, tool)
        if ri["tool_attribution_unknown"]:
            tool_attr_unknown_ids.append(qid)
        for attr in ri["attributed_tools"]:
            tname = attr["tool"]
            rkey = f"r{attr['round']}:{tname}"
            if qid not in tool_cited_items.get(tname, []):
                tool_cited_items.setdefault(tname, []).append(qid)
            if qid not in tool_cited_by_round.get(rkey, []):
                tool_cited_by_round.setdefault(rkey, []).append(qid)

        if rds >= 2:
            r2_tools = [_tool_label(tc) for tc in tcalls if tc.get("round") == 2]
            r2_cited_tools = [a["tool"] for a in ri["attributed_tools"] if a["round"] == 2]
            b_pts = (b0_scores.get(qid) or {}).get("points")
            g_pts = (g2_scores.get(qid) or {}).get("points")
            round2_items.append({
                "id": qid,
                "round2_tools": r2_tools,
                "round2_cited_tools": r2_cited_tools,
                "round2_evidence_cited": bool(r2_cited_tools),
                "attribution_status": ri["attribution_status"],
                "suff_first": ri["suff_first"],
                "suff_after": ri["suff_after"],
                "points_b0": b_pts,
                "points_g2": g_pts,
                "points_improved": (g_pts is not None and b_pts is not None and g_pts > b_pts),
            })

    # 超时探针四分桶：区分仅因时间拦截 vs 调用预算也耗尽 vs 无可执行第 2 轮工具 vs 旧日志未知
    tb_time_only: list[str] = []
    tb_also_budget: list[str] = []
    tb_no_valid: list[str] = []
    tb_unknown: list[str] = []
    for x in time_blocked_items:
        w = x["would_have_run_round2"]
        hv = x["has_valid_round2_tools"]
        hb = x["has_call_budget"]
        if w is None:
            tb_unknown.append(x["id"])
        elif w is True:
            tb_time_only.append(x["id"])
        elif hv is True and hb is False:
            tb_also_budget.append(x["id"])
        else:
            tb_no_valid.append(x["id"])

    return {
        "suff_first": dict(suff_first),
        "stop_reasons": dict(stop_reasons),
        "rounds_dist": {str(k): v for k, v in sorted(rounds_dist.items())},
        "avg_rounds": round(sum(k * v for k, v in rounds_dist.items()) / len(rows), 3) if rows else 0.0,
        "tool_requested": dict(tool_requested),
        "tool_executed": dict(tool_executed),
        "tool_ok": dict(tool_ok),
        "tool_no_new": dict(tool_no_new),
        "tool_error": dict(tool_error),
        "tool_cited_items": {k: sorted(v) for k, v in tool_cited_items.items()},
        "tool_cited_by_round": {k: sorted(v) for k, v in tool_cited_by_round.items()},
        "tool_attribution_unknown_ids": sorted(tool_attr_unknown_ids),
        "fallback_legacy_count": fallback_count,
        "rejected_reasons": dict(rejected_reasons),
        "answerable_stopped_ids": sorted(answerable_stopped_ids),
        "unanswerable_stopped_ids": sorted(unanswerable_stopped_ids),
        "budget_blocked_ids": sorted(budget_blocked_ids),
        "time_blocked": {
            "total": len(time_blocked_items),
            "blocked_by_time_only": tb_time_only,
            "also_out_of_call_budget": tb_also_budget,
            "no_valid_round2_tool": tb_no_valid,
            "unknown_legacy_trace": tb_unknown,
            "items": time_blocked_items,
        },
        "round2": {
            "triggered_count": len(round2_items),
            "round2_cited_count": sum(1 for x in round2_items if x["round2_evidence_cited"]),
            "points_improved_count": sum(1 for x in round2_items if x["points_improved"]),
            "items": round2_items,
        },
    }


def _row_first_hits_key(row: dict) -> Any:
    """优先用有序块摘要 first_hits_sha256，其次 first_hits_meta，存量旧文件退回 retrieved。"""
    if row.get("first_hits_sha256"):
        return ("sha", row["first_hits_sha256"])
    if row.get("first_hits_meta") is not None:
        return ("meta", row["first_hits_meta"])
    return ("cit", row.get("retrieved"))


def _check_version_suite_integrity(
    b0_ver: dict | None,
    g2_ver: dict | None,
    *,
    expected_ids: set[str] | None = None,
    main_version_rules: Any = None,
) -> tuple[bool, list[str]]:
    """严格核查 version-dev 真实回答对照：题集、rows/grades 对齐、as_of、改写与首轮块摘要、配置引擎及零报错。"""
    if b0_ver is None and g2_ver is None:
        return False, []
    issues: list[str] = []
    if b0_ver is None or g2_ver is None:
        return False, ["version_suite_one_sided_missing"]

    b0_g, g2_g = b0_ver.get("grades") or {}, g2_ver.get("grades") or {}
    b0_s, g2_s = b0_ver.get("summary") or {}, g2_ver.get("summary") or {}
    b0_r, g2_r = b0_ver.get("rows") or {}, g2_ver.get("rows") or {}

    if not b0_g or not g2_g or set(b0_g) != set(g2_g):
        issues.append("version_suite_case_set_mismatch")
    if not b0_r or set(b0_r) != set(b0_g):
        issues.append("version_suite_b0_rows_grades_mismatch")
    if not g2_r or set(g2_r) != set(g2_g):
        issues.append("version_suite_g2_rows_grades_mismatch")
    if expected_ids is not None and (set(b0_g) != expected_ids or set(g2_g) != expected_ids):
        issues.append(
            f"version_suite_expected_cases_mismatch:missing_b0={sorted(expected_ids - set(b0_g))},"
            f"missing_g2={sorted(expected_ids - set(g2_g))}"
        )

    if b0_s.get("engine") != "legacy":
        issues.append(f"version_suite_b0_engine:{b0_s.get('engine')}")
    if g2_s.get("engine") != "agent":
        issues.append(f"version_suite_g2_engine:{g2_s.get('engine')}")
    if b0_s.get("version_rules") is None or g2_s.get("version_rules") is None:
        issues.append(
            f"version_suite_version_rules_missing:b0={b0_s.get('version_rules')},g2={g2_s.get('version_rules')}"
        )
    elif b0_s.get("version_rules") != g2_s.get("version_rules"):
        issues.append("version_suite_version_rules_mismatch")
    elif main_version_rules is not None and b0_s.get("version_rules") != main_version_rules:
        issues.append("version_suite_main_version_rules_mismatch")

    b0_llm = {k: v for k, v in (b0_s.get("llm") or {}).items() if k != "judge"}
    g2_llm = {k: v for k, v in (g2_s.get("llm") or {}).items() if k != "judge"}
    if not b0_llm or not g2_llm or b0_llm != g2_llm:
        issues.append("version_suite_llm_mismatch")

    # 逐题核查 as_of、rewrite_digest、first_hits 有序块摘要
    common_ver_ids = sorted(set(b0_r) & set(g2_r))
    diff_as_of: list[str] = []
    missing_rw_digest: list[str] = []
    diff_rw_digest: list[str] = []
    missing_hits_digest: list[str] = []
    diff_hits_digest: list[str] = []
    g2_over_5: list[str] = []

    for cid in common_ver_ids:
        r0, r1 = b0_r[cid], g2_r[cid]
        g0, g1 = b0_g.get(cid) or {}, g2_g.get(cid) or {}
        a0, a1 = r0.get("as_of"), r1.get("as_of")
        if not a0 or not a1 or a0 != a1 or (g0.get("as_of") and g0.get("as_of") != a0) or (g1.get("as_of") and g1.get("as_of") != a1):
            diff_as_of.append(cid)

        rd0, rd1 = r0.get("rewrite_digest"), r1.get("rewrite_digest")
        if not isinstance(rd0, dict) or not rd0.get("queries_sha256") or not isinstance(rd1, dict) or not rd1.get("queries_sha256"):
            missing_rw_digest.append(cid)
        elif rd0.get("queries_sha256") != rd1.get("queries_sha256"):
            diff_rw_digest.append(cid)

        has_h0 = bool(r0.get("first_hits_sha256") or r0.get("first_hits_meta") is not None)
        has_h1 = bool(r1.get("first_hits_sha256") or r1.get("first_hits_meta") is not None)
        if not has_h0 or not has_h1:
            missing_hits_digest.append(cid)
        elif _row_first_hits_key(r0) != _row_first_hits_key(r1):
            diff_hits_digest.append(cid)

        if int(r1.get("llm_calls") or 0) > 5:
            g2_over_5.append(cid)

    if diff_as_of:
        issues.append(f"version_suite_as_of_mismatch:{diff_as_of}")
    if missing_rw_digest:
        issues.append(f"version_suite_rewrite_digest_missing:{missing_rw_digest}")
    if diff_rw_digest:
        issues.append(f"version_suite_rewrite_mismatch:{diff_rw_digest}")
    if missing_hits_digest:
        issues.append(f"version_suite_first_hits_digest_missing:{missing_hits_digest}")
    if diff_hits_digest:
        issues.append(f"version_suite_first_hits_mismatch:{diff_hits_digest}")
    if g2_over_5:
        issues.append(f"version_suite_g2_calls_over_5:{g2_over_5}")

    b0_errs = [cid for cid, g in b0_g.items() if g.get("outcome") == "generation_error"] + [
        cid for cid, r in b0_r.items() if r.get("error")
    ]
    g2_errs = [cid for cid, g in g2_g.items() if g.get("outcome") == "generation_error"] + [
        cid for cid, r in g2_r.items() if r.get("error")
    ]
    if b0_errs:
        issues.append(f"version_suite_b0_generation_errors:{sorted(set(b0_errs))}")
    if g2_errs:
        issues.append(f"version_suite_g2_generation_errors:{sorted(set(g2_errs))}")
    return len(issues) == 0, issues


def _evaluate_adoption(
    alignment: dict[str, Any],
    b0_sum: dict,
    g2_sum: dict,
    b0_rows: dict[str, dict],
    g2_rows: dict[str, dict],
    b0_scores: dict[str, dict],
    g2_scores: dict[str, dict],
    b0_funnel: dict,
    g2_funnel: dict,
    g2_audit: dict,
    version_cmp: dict,
) -> dict[str, Any]:
    """按 docs/agent-workflow.md 第 9 节 4 条采用门槛判定；先做严格完整性与可比性前置校验。"""
    blockers: list[str] = []

    # --- 前置校验：可比性与数据完整性 ---
    if alignment["n_common"] == 0 or alignment["only_in_b0"] or alignment["only_in_g2"]:
        blockers.append("item_set_mismatch")
    if alignment["b0_engine"] != "legacy" or alignment["g2_engine"] != "agent":
        blockers.append(f"engine_mismatch:b0={alignment['b0_engine']},g2={alignment['g2_engine']}")
    if alignment["b0_version_rules"] != alignment["g2_version_rules"]:
        blockers.append(
            f"version_rules_mismatch:b0={alignment['b0_version_rules']},g2={alignment['g2_version_rules']}"
        )
    if not alignment["same_llm_config"]:
        blockers.append("llm_config_mismatch")
    if not alignment["same_as_of"]:
        blockers.append("as_of_mismatch")
    if alignment["diff_first_hits_ids"]:
        blockers.append(f"first_hits_mismatch:{len(alignment['diff_first_hits_ids'])}")
    if alignment["diff_rewrite_ids"]:
        blockers.append(f"rewrite_mismatch:{len(alignment['diff_rewrite_ids'])}")

    missing_b0 = [k for k in _REQUIRED_CORE_METRICS if b0_sum.get(k) is None]
    missing_g2 = [k for k in _REQUIRED_CORE_METRICS if g2_sum.get(k) is None]
    if missing_b0:
        blockers.append(f"missing_core_metrics_b0:{missing_b0}")
    if missing_g2:
        blockers.append(f"missing_core_metrics_g2:{missing_g2}")

    b0_gen_errs = sorted(qid for qid, r in b0_rows.items() if r.get("error") or (b0_scores.get(qid) or {}).get("generation_error"))
    g2_gen_errs = sorted(qid for qid, r in g2_rows.items() if r.get("error") or (g2_scores.get(qid) or {}).get("generation_error"))
    if b0_gen_errs:
        blockers.append(f"b0_generation_errors:{b0_gen_errs}")
    if g2_gen_errs:
        blockers.append(f"g2_generation_errors:{g2_gen_errs}")

    b0_jf = sorted(qid for qid, s in b0_scores.items() if s.get("judge_failed") or (b0_rows.get(qid) or {}).get("judge_error"))
    g2_jf = sorted(qid for qid, s in g2_scores.items() if s.get("judge_failed") or (g2_rows.get(qid) or {}).get("judge_error"))
    if b0_jf or (b0_sum.get("n_judge_failed") or 0) > 0:
        blockers.append(f"b0_judge_failures:{b0_jf or b0_sum.get('n_judge_failed')}")
    if g2_jf or (g2_sum.get("n_judge_failed") or 0) > 0:
        blockers.append(f"g2_judge_failures:{g2_jf or g2_sum.get('n_judge_failed')}")

    if g2_audit["llm_calls_over_5"]:
        blockers.append(f"g2_calls_over_5:{g2_audit['llm_calls_over_5']}")

    if not b0_sum.get("latency_valid") or not g2_sum.get("latency_valid"):
        blockers.append(
            f"latency_invalid:b0={b0_sum.get('latency_valid')},g2={g2_sum.get('latency_valid')}"
        )
    if not b0_sum.get("latency_with_rewrite") or not g2_sum.get("latency_with_rewrite"):
        blockers.append(
            f"latency_missing_rewrite:b0={b0_sum.get('latency_with_rewrite')},g2={g2_sum.get('latency_with_rewrite')}"
        )
    if b0_funnel["attribution_unknown_ids"] or g2_funnel["attribution_unknown_ids"]:
        blockers.append(
            f"attribution_unknown:b0={b0_funnel['attribution_unknown_ids']},g2={g2_funnel['attribution_unknown_ids']}"
        )
    if version_cmp.get("version_suite_issues"):
        blockers.extend(version_cmp["version_suite_issues"])

    # --- 4 条采用门槛（严禁 None 真空通过；保持设计稿原门槛不变）---
    b0_false_ref = sum(1 for s in b0_scores.values() if s.get("refused") and "points" in s)
    g2_false_ref = sum(1 for s in g2_scores.values() if s.get("refused") and "points" in s)

    b0_pts, g2_pts = b0_sum.get("point_coverage"), g2_sum.get("point_coverage")
    rule1 = (
        b0_pts is not None and g2_pts is not None
        and b0_sum.get("false_refusal_rate") is not None and g2_sum.get("false_refusal_rate") is not None
        and g2_false_ref <= b0_false_ref + 1
        and g2_pts >= b0_pts - 0.02 - 1e-9
    )

    b0_cp, g2_cp = b0_sum.get("citation_precision"), g2_sum.get("citation_precision")
    b0_ug, g2_ug = b0_sum.get("ungrounded_claim_rate"), g2_sum.get("ungrounded_claim_rate")
    b0_mr, g2_mr = b0_sum.get("miss_refusal_rate"), g2_sum.get("miss_refusal_rate")
    rule2 = (
        b0_cp is not None and g2_cp is not None
        and b0_ug is not None and g2_ug is not None
        and b0_mr is not None and g2_mr is not None
        and g2_cp >= b0_cp - 0.01 - 1e-9
        and g2_ug <= b0_ug + 0.01 + 1e-9
        and g2_mr <= b0_mr + 1e-9
    )

    b0_ineff = b0_funnel["ineffective_retry_count"]
    g2_ineff = g2_funnel["ineffective_retry_count"]
    b0_p95, g2_p95 = b0_sum.get("latency_p95"), g2_sum.get("latency_p95")
    lat_comparable = bool(
        b0_sum.get("latency_valid") and g2_sum.get("latency_valid")
        and b0_sum.get("latency_with_rewrite") is True
        and g2_sum.get("latency_with_rewrite") is True
    )
    rule3a = (
        b0_ineff > 0
        and not b0_funnel["ineffective_retry_unknown_ids"]
        and not g2_funnel["ineffective_retry_unknown_ids"]
        and g2_ineff <= b0_ineff / 2.0 + 1e-9
        and lat_comparable
        and b0_p95 is not None and g2_p95 is not None and g2_p95 <= b0_p95 + 1e-9
    )

    # 仅当完整且有效的 version-dev 对照齐备时，才允许靠 Rule 3b 通过
    ver_complete = bool(version_cmp.get("version_suite_complete"))
    ver_delta = version_cmp.get("combined_applicable_delta")
    rule3b = bool(ver_complete and ver_delta is not None and ver_delta >= 2)
    rule3 = rule3a or rule3b

    b0_calls, g2_calls = b0_sum.get("llm_calls_mean"), g2_sum.get("llm_calls_mean")
    p95_ok = bool(
        lat_comparable and g2_p95 is not None and (
            g2_p95 <= 15.0 + 1e-9
            or (b0_p95 is not None and g2_p95 <= b0_p95 + 1e-9)
        )
    )
    rule4 = (
        b0_calls is not None and g2_calls is not None
        and g2_calls <= b0_calls + 0.3 + 1e-9
        and p95_ok
    )

    if blockers:
        verdict = "INCONCLUSIVE"
    elif rule1 and rule2 and rule3 and rule4:
        verdict = "ADOPT_G2"
    elif rule1 and rule2 and rule4 and not rule3:
        verdict = "KEEP_G1_ONLY"
    else:
        verdict = "REJECT_G2_INVESTIGATE"

    return {
        "verdict": verdict,
        "review_required": bool(blockers),
        "blockers": blockers,
        "latency_comparable": lat_comparable,
        "rules": {
            "rule1_quality": {
                "pass": rule1,
                "false_refusal_b0": b0_false_ref,
                "false_refusal_g2": g2_false_ref,
                "point_coverage_b0": b0_pts,
                "point_coverage_g2": g2_pts,
            },
            "rule2_faithfulness": {
                "pass": rule2,
                "citation_precision_b0": b0_cp,
                "citation_precision_g2": g2_cp,
                "ungrounded_b0": b0_ug,
                "ungrounded_g2": g2_ug,
                "miss_refusal_b0": b0_mr,
                "miss_refusal_g2": g2_mr,
            },
            "rule3a_ineffective_retry_and_p95": {
                "pass": rule3a,
                "ineffective_retry_b0": b0_ineff,
                "ineffective_retry_g2": g2_ineff,
                "reduction_ratio": round((b0_ineff - g2_ineff) / b0_ineff, 4) if b0_ineff else None,
                "latency_p95_b0": b0_p95,
                "latency_p95_g2": g2_p95,
            },
            "rule3b_version_applicable_cited": {
                "pass": rule3b,
                "version_suite_complete": ver_complete,
                "combined_delta": ver_delta,
                "version_suite": version_cmp,
            },
            "rule4_calls_and_latency": {
                "pass": rule4,
                "llm_calls_mean_b0": b0_calls,
                "llm_calls_mean_g2": g2_calls,
                "latency_p95_g2": g2_p95,
            },
        },
    }


def compare_runs(
    b0: dict,
    g2: dict,
    *,
    dev_items: list[dict] | None = None,
    b0_ver: dict | None = None,
    g2_ver: dict | None = None,
    expected_version_ids: set[str] | None = None,
) -> dict[str, Any]:
    """核心纯函数：比较 B0 与 G2 两组结果（以及可选的 version-dev 真实回答对照）。"""
    b0_rows, g2_rows = b0["rows"], g2["rows"]
    b0_scores, g2_scores = b0["scores"], g2["scores"]
    b0_sum, g2_sum = b0["summary"], g2["summary"]

    common_ids = sorted(set(b0_rows) & set(g2_rows))
    only_b0 = sorted(set(b0_rows) - set(g2_rows))
    only_g2 = sorted(set(g2_rows) - set(b0_rows))

    meta: dict[str, dict] = {}
    for it in (dev_items or []):
        meta[it["id"]] = {
            "type": it.get("type"),
            "answerable": it.get("answerable"),
            "has_evidence": has_evidence(it),
            "refuse_kind": refuse_kind(it),
            "private": bool(it.get("private")),
        }

    # 1. 对齐核查（优先用 first_hits_sha256 / rewrite_digest，存量旧文件平滑退回 retrieved）
    same_first_hits = [qid for qid in common_ids if _row_first_hits_key(b0_rows[qid]) == _row_first_hits_key(g2_rows[qid])]
    diff_first_hits = [qid for qid in common_ids if qid not in set(same_first_hits)]

    diff_rewrite_ids: list[str] = []
    rewrite_checked = 0
    for qid in common_ids:
        rd0, rd1 = b0_rows[qid].get("rewrite_digest"), g2_rows[qid].get("rewrite_digest")
        if rd0 is not None and rd1 is not None:
            rewrite_checked += 1
            if rd0.get("queries_sha256") != rd1.get("queries_sha256"):
                diff_rewrite_ids.append(qid)

    same_as_of = all(b0_rows[qid].get("as_of") == g2_rows[qid].get("as_of") for qid in common_ids)

    # 引擎推断：优先读 summary["engine"]，缺失时从行结构推断
    b0_engine = b0_sum.get("engine") or ("agent" if any(_is_g2_row(r) for r in b0_rows.values()) else "legacy")
    g2_engine = g2_sum.get("engine") or ("agent" if any(_is_g2_row(r) for r in g2_rows.values()) else "legacy")
    same_llm = bool(b0_sum.get("llm") and g2_sum.get("llm") and b0_sum.get("llm") == g2_sum.get("llm"))

    alignment = {
        "n_common": len(common_ids),
        "only_in_b0": only_b0,
        "only_in_g2": only_g2,
        "same_first_hits_count": len(same_first_hits),
        "diff_first_hits_ids": diff_first_hits,
        "rewrite_digest_checked": rewrite_checked,
        "diff_rewrite_ids": diff_rewrite_ids,
        "same_as_of": same_as_of,
        "same_llm_config": same_llm,
        "b0_engine": b0_engine,
        "g2_engine": g2_engine,
        "b0_version_rules": b0_sum.get("version_rules"),
        "g2_version_rules": g2_sum.get("version_rules"),
        "b0_latency_valid": b0_sum.get("latency_valid"),
        "g2_latency_valid": g2_sum.get("latency_valid"),
        "b0_latency_with_rewrite": b0_sum.get("latency_with_rewrite"),
        "g2_latency_with_rewrite": g2_sum.get("latency_with_rewrite"),
    }

    # 2. 统一漏斗与精确证据归因
    b0_common_rows = {qid: b0_rows[qid] for qid in common_ids}
    g2_common_rows = {qid: g2_rows[qid] for qid in common_ids}
    b0_funnel = _funnel_summary(b0_common_rows)
    g2_funnel = _funnel_summary(g2_common_rows)

    # 3. 逐题跨组收益与退化（严格区分"跨组要点变化"与"工具实际引用贡献"）
    points_improved: list[dict[str, Any]] = []
    points_regressed: list[dict[str, Any]] = []
    false_refusal_rescued: list[str] = []
    false_refusal_added: list[str] = []
    leak_fixed: list[str] = []
    leak_added: list[str] = []
    calls_saved: list[dict[str, Any]] = []
    calls_increased: list[dict[str, Any]] = []
    pts_improved_with_tool_cite: list[str] = []
    pts_improved_without_tool_cite: list[str] = []

    for qid in common_ids:
        s0, s1 = b0_scores[qid], g2_scores[qid]
        p0, p1 = s0.get("points"), s1.get("points")
        g2_ri = g2_funnel["per_item"][qid]
        if p0 is not None and p1 is not None:
            if p1 > p0 + 1e-9:
                entry = {
                    "id": qid, "b0": round(p0, 3), "g2": round(p1, 3),
                    "g2_retried": g2_ri["did_retry"],
                    "g2_new_cited": g2_ri["new_evidence_cited"],
                    "g2_attributed_tools": g2_ri["attributed_tools"],
                    "g2_attribution_status": g2_ri["attribution_status"],
                }
                points_improved.append(entry)
                if g2_ri["did_retry"] and g2_ri["new_evidence_cited"] is True:
                    pts_improved_with_tool_cite.append(qid)
                else:
                    pts_improved_without_tool_cite.append(qid)
            elif p1 < p0 - 1e-9:
                points_regressed.append({
                    "id": qid, "b0": round(p0, 3), "g2": round(p1, 3),
                    "g2_retried": g2_ri["did_retry"],
                    "g2_new_cited": g2_ri["new_evidence_cited"],
                })
        if "points" in s0 and "points" in s1:
            if s0.get("refused") and not s1.get("refused"):
                false_refusal_rescued.append(qid)
            elif not s0.get("refused") and s1.get("refused"):
                false_refusal_added.append(qid)
        if "leaked" in s0 and "leaked" in s1:
            if s0["leaked"] and not s1["leaked"]:
                leak_fixed.append(qid)
            elif not s0["leaked"] and s1["leaked"]:
                leak_added.append(qid)
        c0, c1 = int(b0_rows[qid].get("llm_calls") or 0), int(g2_rows[qid].get("llm_calls") or 0)
        if c1 < c0:
            calls_saved.append({"id": qid, "b0": c0, "g2": c1, "delta": c1 - c0})
        elif c1 > c0:
            calls_increased.append({"id": qid, "b0": c0, "g2": c1, "delta": c1 - c0})

    # 将 L4 拆分：工具带来新引用且要点改善 vs 未引用工具新证据但要点变化
    g2_funnel["L4_points_improved_with_tool_citation_count"] = len(pts_improved_with_tool_cite)
    g2_funnel["L4_points_improved_with_tool_citation_ids"] = sorted(pts_improved_with_tool_cite)
    g2_funnel["points_improved_without_tool_citation_ids"] = sorted(pts_improved_without_tool_cite)

    # 4. 版本专项汇总与完整性校验
    dev_ver_ids = [qid for qid in common_ids if (meta.get(qid) or {}).get("type") == "version"]
    dev_ver_b0 = sum(1 for qid in dev_ver_ids if b0_rows[qid].get("found") and (b0_scores[qid].get("evidence_cited") or 0) >= 1.0)
    dev_ver_g2 = sum(1 for qid in dev_ver_ids if g2_rows[qid].get("found") and (g2_scores[qid].get("evidence_cited") or 0) >= 1.0)
    ver_complete, ver_issues = _check_version_suite_integrity(
        b0_ver, g2_ver, expected_ids=expected_version_ids, main_version_rules=b0_sum.get("version_rules"),
    )

    version_cmp: dict[str, Any] = {
        "dev_version_ids": dev_ver_ids,
        "dev_version_full_cited_b0": dev_ver_b0,
        "dev_version_full_cited_g2": dev_ver_g2,
        "dev_version_delta": dev_ver_g2 - dev_ver_b0,
        "version_dev_included": bool(b0_ver and g2_ver),
        "version_suite_complete": ver_complete,
        "version_suite_issues": ver_issues,
        "version_dev_applicable_b0": None,
        "version_dev_applicable_g2": None,
        "version_dev_delta": None,
        "version_dev_cases": [],
        "combined_applicable_delta": None,
    }
    if b0_ver and g2_ver:
        vb0_s, vg2_s = b0_ver.get("summary") or {}, g2_ver.get("summary") or {}
        vb0_g, vg2_g = b0_ver.get("grades") or {}, g2_ver.get("grades") or {}
        v_ids = sorted(set(vb0_g) & set(vg2_g))
        app_b0 = int(vb0_s.get("applicable_cited_count") or 0)
        app_g2 = int(vg2_s.get("applicable_cited_count") or 0)
        version_cmp.update({
            "version_dev_n": len(v_ids),
            "version_dev_applicable_b0": app_b0,
            "version_dev_applicable_g2": app_g2,
            "version_dev_delta": app_g2 - app_b0,
            "version_dev_outcomes_b0": vb0_s.get("outcomes"),
            "version_dev_outcomes_g2": vg2_s.get("outcomes"),
            "version_dev_lookup_versions_g2": vg2_s.get("lookup_versions_cases"),
            "combined_applicable_delta": (dev_ver_g2 - dev_ver_b0) + (app_g2 - app_b0) if ver_complete else None,
            "version_dev_cases": [
                {
                    "id": cid,
                    "b0_outcome": vb0_g[cid]["outcome"],
                    "g2_outcome": vg2_g[cid]["outcome"],
                    "b0_cited": vb0_g[cid]["cited_applicable"] or vb0_g[cid]["cited_wrong"],
                    "g2_cited": vg2_g[cid]["cited_applicable"] or vg2_g[cid]["cited_wrong"],
                    "g2_lookup_versions": vg2_g[cid]["used_lookup_versions"],
                    "g2_needs_clarification": vg2_g[cid]["needs_clarification"],
                }
                for cid in v_ids
            ],
        })

    # 5. 指标对比 + 调用/缓存核对 + G2 行为 + 前置校验与判定
    metric_keys = (
        "false_refusal_rate", "miss_refusal_rate", "refusal_rate", "n_unstated_missing",
        "n_generation_errors", "n_judge_failed",
        "evidence_cited", "citation_precision", "uncited_claim_rate", "point_coverage",
        "ungrounded_claim_rate", "ungrounded_claim_rate_unanswerable", "n_ungrounded_answers",
        "latency_p50", "latency_p95", "latency_mean", "latency_no_rewrite_p95", "llm_calls_mean",
    )
    metrics_table = {}
    for k in metric_keys:
        v0, v1 = b0_sum.get(k), g2_sum.get(k)
        delta = round(v1 - v0, 4) if isinstance(v0, (int, float)) and isinstance(v1, (int, float)) else None
        metrics_table[k] = {"b0": v0, "g2": v1, "delta": delta}

    b0_audit = _call_audit(b0_common_rows)
    g2_audit = _call_audit(g2_common_rows)
    agent_stats = _agent_behavior(g2_common_rows, g2_funnel["per_item"], meta, b0_scores, g2_scores)
    adoption = _evaluate_adoption(
        alignment, b0_sum, g2_sum, b0_common_rows, g2_common_rows, b0_scores, g2_scores,
        b0_funnel, g2_funnel, g2_audit, version_cmp,
    )

    b0_funnel_out = {k: v for k, v in b0_funnel.items() if k != "per_item"}
    g2_funnel_out = {k: v for k, v in g2_funnel.items() if k != "per_item"}

    return {
        "alignment": alignment,
        "metrics": metrics_table,
        "cost": {
            "b0": b0_sum.get("cost"),
            "g2": g2_sum.get("cost"),
            "b0_cache_hits": b0_sum.get("cache_hits"),
            "g2_cache_hits": g2_sum.get("cache_hits"),
        },
        "call_audit": {"b0": b0_audit, "g2": g2_audit},
        "funnel": {"b0": b0_funnel_out, "g2": g2_funnel_out},
        "per_item_diff": {
            "points_improved": points_improved,
            "points_regressed": points_regressed,
            "false_refusal_rescued": false_refusal_rescued,
            "false_refusal_added": false_refusal_added,
            "leak_fixed": leak_fixed,
            "leak_added": leak_added,
            "calls_saved": calls_saved,
            "calls_increased": calls_increased,
        },
        "agent_behavior": agent_stats,
        "version_comparison": version_cmp,
        "adoption": adoption,
    }


def format_report(rep: dict[str, Any]) -> str:
    """输出简洁可读的中文对照摘要。"""
    al = rep["alignment"]
    fb, fg = rep["funnel"]["b0"], rep["funnel"]["g2"]
    ag = rep["agent_behavior"]
    ad = rep["adoption"]
    tb = ag["time_blocked"]
    lines = [
        f"=== S5 B0 vs G2 对照（共同题数 {al['n_common']}，首轮检索一致 {al['same_first_hits_count']}/{al['n_common']}）===",
        f"对齐：engine=({al['b0_engine']}, {al['g2_engine']})  version_rules=({al['b0_version_rules']}, {al['g2_version_rules']})  "
        f"same_as_of={al['same_as_of']}  same_llm={al['same_llm_config']}  "
        f"latency_valid=({al['b0_latency_valid']}, {al['g2_latency_valid']})  "
        f"with_rewrite=({al['b0_latency_with_rewrite']}, {al['g2_latency_with_rewrite']})",
        "",
        "【核心指标】",
    ]
    for k in ("false_refusal_rate", "miss_refusal_rate", "point_coverage", "citation_precision",
              "ungrounded_claim_rate", "llm_calls_mean", "latency_p50", "latency_p95"):
        m = rep["metrics"][k]
        lines.append(f"  {k:<24} B0={m['b0']}  G2={m['g2']}  delta={m['delta']}")
    lines += [
        "",
        "【四层补查漏斗与统一无效补查】",
        f"  B0: 补查={fb['retried_count']}  L1执行={fb['L1_tool_executed_count']}  L2新增={fb['L2_added_new_info_count']}  "
        f"L3被引用={fb['L3_new_evidence_cited_count']}  档位提升={fb['suff_improved_count']}  无效补查={fb['ineffective_retry_count']}",
        f"  G2: 补查={fg['retried_count']}  L1执行={fg['L1_tool_executed_count']}  L2新增={fg['L2_added_new_info_count']}  "
        f"L3被引用={fg['L3_new_evidence_cited_count']}  L4工具引用且要点改善={fg['L4_points_improved_with_tool_citation_count']}  "
        f"档位提升={fg['suff_improved_count']}  无效补查={fg['ineffective_retry_count']}  归因未知={fg['attribution_unknown_count']}",
        "",
        "【G2 自主决策与预算】",
        f"  首轮档位={ag['suff_first']}  停止原因={ag['stop_reasons']}  轮数={ag['rounds_dist']}",
        f"  工具执行={ag['tool_executed']}  工具被引用={ag['tool_cited_items']}  兜底={ag['fallback_legacy_count']}  "
        f"第2轮触发={ag['round2']['triggered_count']}（第2轮被引用={ag['round2']['round2_cited_count']}）",
        f"  8秒拦截={tb['total']}（仅受时间拦截={len(tb['blocked_by_time_only'])}，"
        f"调用预算也已耗尽={len(tb['also_out_of_call_budget'])}，"
        f"无可执行工具={len(tb['no_valid_round2_tool'])}"
        + (f"，旧日志未探针={len(tb['unknown_legacy_trace'])}" if tb["unknown_legacy_trace"] else "")
        + "）",
        f"  调用上限核查：G2 最大 {rep['call_audit']['g2']['llm_calls_max']} 次，超5次={rep['call_audit']['g2']['llm_calls_over_5']}",
        "",
        f"【设计稿第 9 节判定】verdict = {ad['verdict']}" + ("（需人工复核前置阻塞项）" if ad["review_required"] else ""),
    ]
    if ad["blockers"]:
        lines.append(f"  前置阻塞项：{ad['blockers']}")
    for rk, rv in ad["rules"].items():
        lines.append(f"  {rk:<34} pass={rv['pass']}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="S5 B0 vs G2 离线对照统计与判定")
    ap.add_argument("b0", type=Path, help="B0（legacy）评测结果 JSON")
    ap.add_argument("g2", type=Path, help="G2（agent）评测结果 JSON")
    ap.add_argument("--b0-ver", type=Path, help="B0 版本专项结果 JSON（可选）")
    ap.add_argument("--g2-ver", type=Path, help="G2 版本专项结果 JSON（可选）")
    ap.add_argument("--private", action="store_true", default=True, help="加载全量 dev 题元数据（默认开启）")
    ap.add_argument("--public-only", action="store_true", help="仅加载公开 dev 题元数据")
    ap.add_argument("--out", type=Path, help="把完整 JSON 报告写入该路径")
    args = ap.parse_args()

    b0 = json.loads(args.b0.read_text(encoding="utf-8"))
    g2 = json.loads(args.g2.read_text(encoding="utf-8"))
    b0_ver = json.loads(args.b0_ver.read_text(encoding="utf-8")) if args.b0_ver else None
    g2_ver = json.loads(args.g2_ver.read_text(encoding="utf-8")) if args.g2_ver else None
    dev_items = load("dev", private=not args.public_only)
    expected_ver_ids = None
    if b0_ver is not None or g2_ver is not None:
        from evals.version_dev import load_cases
        expected_ver_ids = {c["id"] for c in load_cases(private=not args.public_only)}

    rep = compare_runs(
        b0, g2, dev_items=dev_items, b0_ver=b0_ver, g2_ver=g2_ver, expected_version_ids=expected_ver_ids,
    )
    print(format_report(rep))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n完整对照报告已写入 {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
