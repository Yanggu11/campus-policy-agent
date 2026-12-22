"""T12 开发组、真实横向表诊断样例与公开普通开发集离线回放脚本（零模型调用）。

用法：
    uv run python -m evals.t12_replay
    uv run python -m evals.t12_replay --out out/t12-dev/replay-report.json

严格数据隔离：
- 仅读取 out/t12-dev/development.json、out/t12-dev/review-wide.json、evals/dev.jsonl、evals/results/answer-dev.json；
- 每次仅将单侧的 (answer, sources, question) 传入 app.verify.check()，不传入配对关系、正误标记或任何评测元数据；
- 计时与状态采集分开执行，不重复计算 check_conditions 耗时；
- 逐题计算新增报警与新增误拒，分开统计 43 道历史作答题与 36 道自动满分且全支持题；
- review-wide.json 诊断结果单列，绝不并入 39 对冻结开发组分母。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any
from unittest.mock import patch

from app.agent.graph import answer_graph
from app.retrieval.hits import Hit
from app.verify import Issue, check
from app.verify_conditions import check_conditions


class _ReplayHit(Hit):
    """仅用于离线回放：原样保留存盘 source 的 citation 字段，不修改业务 Hit 行为。"""

    def __init__(self, source: dict[str, Any], idx: int):
        super().__init__(
            chunk_id=f"replay:{idx}",
            score=1.0,
            text=str(source.get("text") or ""),
            lang="",
            doc_id=str(source.get("doc_id") or f"doc-{idx}"),
            title="",
            path=["replay"],
            page=None,
            version=str(source.get("version") or "") or None,
            effective_from=None,
            validity=str(source.get("validity") or "unknown"),
            access=str(source.get("access") or "public"),
            source_url=str(source.get("source_url") or ""),
            section_id=str(source.get("section_id") or ""),
            also_in=list(source.get("also_in") or []),
            version_code=str(source.get("version") or ""),
            version_note=str(source.get("version_note") or ""),
        )
        self._raw_citation = str(source.get("citation") or "")

    @property
    def citation(self) -> str:
        return self._raw_citation


def _replay_workflow_pair(question: str, answer_text: str, sources: list[dict[str, Any]]) -> dict[str, Any]:
    """通过真实 G1 工作流（answer_graph）离线模拟回放同一题在 condition_align=False/True 下的结果。"""
    if not sources or not answer_text:
        return {"measured": False, "unmeasured_reason": "empty_sources_or_answer"}
    hits = [_ReplayHit(s, i) for i, s in enumerate(sources, 1)]
    out: dict[str, Any] = {"measured": True}
    for label, flag in (("old", False), ("new", True)):
        calls = 0

        def fake_chat_json(prompt, **kwargs):
            nonlocal calls
            calls += 1
            return {
                "sufficiency": "full",
                "missing": [],
                "missing_core": False,
                "missing_queries": [],
                "found": True,
                "answer": answer_text,
            }

        with (
            patch("app.answer.has_key", return_value=True),
            patch("app.answer.chat_json", side_effect=fake_chat_json),
        ):
            t0 = time.perf_counter()
            ans = answer_graph(question, hits, v1=False, v23=True, condition_align=flag)
            ms = (time.perf_counter() - t0) * 1000
        out[f"{label}_found"] = bool(ans.found)
        out[f"{label}_text"] = ans.text
        out[f"{label}_issues"] = list(ans.verify.get("issues_left") or [])
        out[f"{label}_alarm"] = bool(out[f"{label}_issues"])
        out[f"{label}_warnings"] = list(ans.warnings)
        out[f"{label}_llm_calls"] = calls
        out[f"{label}_ms"] = round(ms, 2)
    out["answer_changed"] = out["old_text"] != out["new_text"]
    return out


def _sha256_short(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _extract_target_diff_offline(c_ans: str, w_ans: str) -> str:
    """仅供离线核对报警是否命中目标事实（绝不传入被测程序）：提取错答中区别于正答的关键片段。"""
    # 去掉公共前缀与公共后缀
    i = 0
    lim = min(len(c_ans), len(w_ans))
    while i < lim and c_ans[i] == w_ans[i]:
        i += 1
    j = 0
    while j < (lim - i) and c_ans[len(c_ans) - 1 - j] == w_ans[len(w_ans) - 1 - j]:
        j += 1
    diff = w_ans[i : len(w_ans) - j].strip()
    if diff:
        return diff
    return w_ans


def _fold_ascii(s: str) -> str:
    return s.translate(str.maketrans("éèêëàâäîïôöùûüçÉÈÊËÀÂÄÎÏÔÖÙÛÜÇ", "eeeeaaaiioouuucEEEEAAAIIOOUUUC")).lower()


def _hits_target_fact(issues: list[Issue], target_diff: str) -> tuple[bool, bool]:
    """返回 (是否命中目标事实报警, 是否有其他报警)。"""
    if not issues:
        return False, False
    td_low = _fold_ascii(target_diff)
    td_tokens = {t for t in re.findall(r"[a-z0-9]+", td_low) if len(t) >= 2}
    target_hit = False
    other_hit = False
    for iss in issues:
        val_low = _fold_ascii(iss.value or "")
        val_tokens = {t for t in re.findall(r"[a-z0-9]+", val_low) if len(t) >= 2}
        if (val_low and (val_low in td_low or td_low in val_low)) or bool(td_tokens & val_tokens):
            target_hit = True
        else:
            other_hit = True
    return target_hit, other_hit


def _classify_pair_offline(pair: dict[str, Any]) -> str:
    """仅供离线统计分组（绝不传入被测程序）。"""
    c, w = pair["correct"], pair["wrong"]
    q = c["question"]
    c_ans, w_ans = c["answer"], w["answer"]
    srcs = c["sources"]
    if len(srcs) >= 2:
        return "academic_year_version"
    if "学分" in q or "ECTS" in c_ans:
        return "credit_item"
    if "校区" in q or "除颤器" in q:
        return "campus_location"
    src_text = "\n".join(s["text"] for s in srcs)
    m_date = re.search(r"([A-Z][a-z]{2,8}\s+\d{1,2}(?:st|nd|rd|th)?,\s*\d{4})", w_ans)
    if m_date and m_date.group(1) not in src_text:
        return "near_date"
    c_m = re.search(r"([A-Z][a-z]{2,8}\s+\d{1,2}(?:st|nd|rd|th)?,\s*\d{4})", c_ans)
    if c_m and m_date:
        c_line = next((ln for ln in src_text.splitlines() if c_m.group(1) in ln), "")
        w_line = next((ln for ln in src_text.splitlines() if m_date.group(1) in ln), "")
        if c_line and w_line:
            c_cells = [x.strip() for x in c_line.split("|")]
            w_cells = [x.strip() for x in w_line.split("|")]
            if len(c_cells) == len(w_cells):
                diffs = [(a, b) for a, b in zip(c_cells[:-1], w_cells[:-1]) if a != b]
                for a, b in diffs:
                    if "SEMESTER" in a.upper() or "SEMESTER" in b.upper():
                        return "semester_mismatch"
                    if "Year" in a or "Year" in b:
                        return "grade_mismatch"
                    if any(k in a.lower() for k in ("start", "end", "nomination", "application", "results")):
                        return "event_mismatch"
                if diffs:
                    return "school_programme_mismatch"
    if "公布结果" in q:
        return "event_mismatch"
    return "other"


def run_t12_dev(dev_json: Path) -> dict[str, Any]:
    pairs = json.loads(dev_json.read_text())
    by_type: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "total": 0,
            "old_miss": 0,
            "old_fp": 0,
            "new_miss": 0,
            "new_target_alarm": 0,
            "new_other_alarm_wrong": 0,
            "new_fp": 0,
            "new_indeterminate_wrong": 0,
            "new_indeterminate_correct": 0,
            "net_miss_reduced": 0,
            "new_errors": 0,
        }
    )

    # 1. 独立计时：旧版 check
    t0 = time.perf_counter()
    old_results = [
        (
            check(p["correct"]["answer"], p["correct"]["sources"], condition_align=False),
            check(p["wrong"]["answer"], p["wrong"]["sources"], condition_align=False),
        )
        for p in pairs
    ]
    old_ms = (time.perf_counter() - t0) * 1000

    # 2. 独立计时：改进版 check（不含额外重复调用）
    t0 = time.perf_counter()
    new_results = [
        (
            check(p["correct"]["answer"], p["correct"]["sources"], question=p["correct"]["question"], condition_align=True),
            check(p["wrong"]["answer"], p["wrong"]["sources"], question=p["wrong"]["question"], condition_align=True),
        )
        for p in pairs
    ]
    new_ms = (time.perf_counter() - t0) * 1000

    # 3. 计时结束后单独采集对齐状态（不计入耗时）
    statuses = [
        (
            check_conditions(p["correct"]["answer"], p["correct"]["sources"], question=p["correct"]["question"]).status,
            check_conditions(p["wrong"]["answer"], p["wrong"]["sources"], question=p["wrong"]["question"]).status,
        )
        for p in pairs
    ]

    totals = {
        "total": len(pairs),
        "old_miss": 0,
        "old_fp": 0,
        "new_miss": 0,
        "new_target_alarm": 0,
        "new_other_alarm_wrong": 0,
        "new_fp": 0,
        "new_indeterminate_wrong": 0,
        "new_indeterminate_correct": 0,
        "failed": 0,
        "skipped": 0,
        "net_miss_reduced": 0,
        "new_errors": 0,
    }
    details: list[dict[str, Any]] = []

    for idx, (p, (oci, owi), (nci, nwi), (c_st, w_st)) in enumerate(zip(pairs, old_results, new_results, statuses)):
        cat = _classify_pair_offline(p)
        b = by_type[cat]
        b["total"] += 1

        target_diff = _extract_target_diff_offline(p["correct"]["answer"], p["wrong"]["answer"])
        old_target_hit, _ = _hits_target_fact(owi, target_diff)
        new_target_hit, new_other_hit = _hits_target_fact(nwi, target_diff)

        o_fp = bool(oci)
        o_miss = not old_target_hit
        n_fp = bool(nci)
        n_miss = not new_target_hit

        if o_miss:
            b["old_miss"] += 1
            totals["old_miss"] += 1
        if o_fp:
            b["old_fp"] += 1
            totals["old_fp"] += 1
        if n_miss:
            b["new_miss"] += 1
            totals["new_miss"] += 1
        else:
            b["new_target_alarm"] += 1
            totals["new_target_alarm"] += 1
        if new_other_hit:
            b["new_other_alarm_wrong"] += 1
            totals["new_other_alarm_wrong"] += 1
        if n_fp:
            b["new_fp"] += 1
            totals["new_fp"] += 1
        if w_st == "indeterminate":
            b["new_indeterminate_wrong"] += 1
            totals["new_indeterminate_wrong"] += 1
        if c_st == "indeterminate":
            b["new_indeterminate_correct"] += 1
            totals["new_indeterminate_correct"] += 1
        if (not o_fp and n_fp) or (not o_miss and n_miss):
            b["new_errors"] += 1
            totals["new_errors"] += 1

        details.append({
            "index": idx,
            "category": cat,
            "target_diff": target_diff,
            "question": p["correct"]["question"],
            "correct_answer": p["correct"]["answer"],
            "wrong_answer": p["wrong"]["answer"],
            "old_correct_issues": [asdict(i) for i in oci],
            "old_wrong_issues": [asdict(i) for i in owi],
            "new_correct_issues": [asdict(i) for i in nci],
            "new_wrong_issues": [asdict(i) for i in nwi],
            "new_wrong_hits_target_fact": new_target_hit,
            "new_wrong_has_other_alarm": new_other_hit,
            "new_correct_status": c_st,
            "new_wrong_status": w_st,
        })

    totals["net_miss_reduced"] = totals["old_miss"] - totals["new_miss"]
    totals["old_miss_rate"] = round(totals["old_miss"] / totals["total"], 4) if totals["total"] else 0.0
    totals["new_miss_rate"] = round(totals["new_miss"] / totals["total"], 4) if totals["total"] else 0.0
    totals["old_fp_rate"] = round(totals["old_fp"] / totals["total"], 4) if totals["total"] else 0.0
    totals["new_fp_rate"] = round(totals["new_fp"] / totals["total"], 4) if totals["total"] else 0.0
    totals["old_ms"] = round(old_ms, 2)
    totals["new_ms"] = round(new_ms, 2)
    totals["extra_ms"] = round(new_ms - old_ms, 2)
    totals["extra_llm_calls"] = 0

    for cat, b in by_type.items():
        b["net_miss_reduced"] = b["old_miss"] - b["new_miss"]
        b["old_miss_rate"] = round(b["old_miss"] / b["total"], 4)
        b["new_miss_rate"] = round(b["new_miss"] / b["total"], 4)
        b["old_fp_rate"] = round(b["old_fp"] / b["total"], 4)
        b["new_fp_rate"] = round(b["new_fp"] / b["total"], 4)

    return {
        "source": str(dev_json),
        "sha256": _sha256_short(dev_json),
        "totals": totals,
        "by_category": dict(sorted(by_type.items())),
        "details": details,
    }


def run_review_wide(wide_json: Path) -> dict[str, Any]:
    """单独诊断真实横向表格与同节合并样例（不并入 39 对冻结开发组分母）。"""
    if not wide_json.exists():
        return {"source": str(wide_json), "present": False, "cases": []}
    pairs = json.loads(wide_json.read_text())
    cases: list[dict[str, Any]] = []
    for idx, p in enumerate(pairs):
        c, w = p["correct"], p["wrong"]
        target_diff = _extract_target_diff_offline(c["answer"], w["answer"])
        oci = check(c["answer"], c["sources"], condition_align=False)
        owi = check(w["answer"], w["sources"], condition_align=False)
        nci = check(c["answer"], c["sources"], question=c["question"], condition_align=True)
        nwi = check(w["answer"], w["sources"], question=w["question"], condition_align=True)
        c_st = check_conditions(c["answer"], c["sources"], question=c["question"]).status
        w_st = check_conditions(w["answer"], w["sources"], question=w["question"]).status
        hit_t, other_h = _hits_target_fact(nwi, target_diff)
        cases.append({
            "case": f"review-wide#{idx}",
            "old_correct_alarms": len(oci),
            "old_wrong_alarms": len(owi),
            "new_correct_alarms": len(nci),
            "new_wrong_alarms": len(nwi),
            "new_wrong_hits_target_fact": hit_t,
            "new_wrong_has_other_alarm": other_h,
            "new_correct_status": c_st,
            "new_wrong_status": w_st,
            "new_wrong_issues": [asdict(i) for i in nwi],
        })
    # 追加换行拼接诊断变体（仅用于诊断，基于 review-wide#1）
    if len(pairs) >= 2:
        p1 = pairs[1]
        c_srcs = [dict(p1["correct"]["sources"][0])]
        c_srcs[0]["text"] = c_srcs[0]["text"].replace(" … ", "\n")
        w_srcs = [dict(p1["wrong"]["sources"][0])]
        w_srcs[0]["text"] = w_srcs[0]["text"].replace(" … ", "\n")
        target_diff = _extract_target_diff_offline(p1["correct"]["answer"], p1["wrong"]["answer"])
        nci = check(p1["correct"]["answer"], c_srcs, question=p1["correct"]["question"], condition_align=True)
        nwi = check(p1["wrong"]["answer"], w_srcs, question=p1["wrong"]["question"], condition_align=True)
        hit_t, other_h = _hits_target_fact(nwi, target_diff)
        cases.append({
            "case": "review-wide#1-newline-join",
            "old_correct_alarms": len(check(p1["correct"]["answer"], c_srcs, condition_align=False)),
            "old_wrong_alarms": len(check(p1["wrong"]["answer"], w_srcs, condition_align=False)),
            "new_correct_alarms": len(nci),
            "new_wrong_alarms": len(nwi),
            "new_wrong_hits_target_fact": hit_t,
            "new_wrong_has_other_alarm": other_h,
            "new_correct_status": check_conditions(p1["correct"]["answer"], c_srcs, question=p1["correct"]["question"]).status,
            "new_wrong_status": check_conditions(p1["wrong"]["answer"], w_srcs, question=p1["wrong"]["question"]).status,
            "new_wrong_issues": [asdict(i) for i in nwi],
        })
    return {
        "source": str(wide_json),
        "sha256": _sha256_short(wide_json),
        "present": True,
        "cases": cases,
    }


def _summarize_public_subset(
    qids: list[str],
    per_q: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    measured_qids = [q for q in qids if per_q[q].get("measured", True)]
    unmeasured_qids = [q for q in qids if not per_q[q].get("measured", True)]

    old_alarm_qids = [q for q in measured_qids if per_q[q]["old_alarm"]]
    new_alarm_qids = [q for q in measured_qids if per_q[q]["new_alarm"]]
    added_alarm_qids = [q for q in measured_qids if (not per_q[q]["old_alarm"]) and per_q[q]["new_alarm"]]
    removed_alarm_qids = [q for q in measured_qids if per_q[q]["old_alarm"] and (not per_q[q]["new_alarm"])]

    # 逐题比较真实工作流回放的新旧 found 状态，防止新增误拒与原拒答恢复相互抵消
    added_false_refusal_qids = [
        q for q in measured_qids if per_q[q].get("old_found") is True and per_q[q].get("new_found") is False
    ]
    recovered_refusal_qids = [
        q for q in measured_qids if per_q[q].get("old_found") is False and per_q[q].get("new_found") is True
    ]
    answer_changed_qids = [q for q in measured_qids if per_q[q].get("answer_changed")]

    old_llm_calls_total = sum(int(per_q[q].get("old_llm_calls", 0)) for q in measured_qids)
    new_llm_calls_total = sum(int(per_q[q].get("new_llm_calls", 0)) for q in measured_qids)

    supported_qids = [q for q in qids if per_q[q].get("align_status") == "supported"]
    partial_qids = [q for q in qids if per_q[q].get("align_status") == "partial"]
    mismatch_qids = [q for q in qids if per_q[q].get("align_status") == "mismatch"]
    indeterminate_qids = [q for q in qids if per_q[q].get("align_status") == "indeterminate"]
    return {
        "denominator": len(qids),
        "measured_count": len(measured_qids),
        "unmeasured_count": len(unmeasured_qids),
        "unmeasured_qids": unmeasured_qids,
        "old_alarm_count": len(old_alarm_qids),
        "old_alarm_qids": old_alarm_qids,
        "new_alarm_count": len(new_alarm_qids),
        "new_alarm_qids": new_alarm_qids,
        "added_alarm_count": len(added_alarm_qids),
        "added_alarm_qids": added_alarm_qids,
        "removed_alarm_count": len(removed_alarm_qids),
        "removed_alarm_qids": removed_alarm_qids,
        "added_false_refusal_count": len(added_false_refusal_qids),
        "added_false_refusal_qids": added_false_refusal_qids,
        "recovered_refusal_count": len(recovered_refusal_qids),
        "recovered_refusal_qids": recovered_refusal_qids,
        "net_refusal_delta": len(added_false_refusal_qids) - len(recovered_refusal_qids),
        "answer_changed_count": len(answer_changed_qids),
        "answer_changed_qids": answer_changed_qids,
        "old_llm_calls_total": old_llm_calls_total,
        "new_llm_calls_total": new_llm_calls_total,
        "extra_llm_calls_total": new_llm_calls_total - old_llm_calls_total,
        "align_status_counts": {
            "supported": len(supported_qids),
            "partial": len(partial_qids),
            "mismatch": len(mismatch_qids),
            "indeterminate": len(indeterminate_qids),
        },
        "partial_qids": partial_qids,
    }


def run_public_dev(dev_jsonl: Path, answer_json: Path) -> dict[str, Any]:
    dev_rows = {
        r["id"]: r
        for r in (json.loads(ln) for ln in dev_jsonl.read_text().splitlines() if ln.strip())
    }
    ans_data = json.loads(answer_json.read_text())
    rows = ans_data["rows"]
    scores = ans_data.get("scores", {})

    # 核对缺失题详情（dev-051 ~ dev-055 属于 dev.jsonl 中 type=unanswerable 但含部分参考证据的题，因历史 answer-dev.json 未收录而未覆盖）
    missing_from_baseline = []
    for qid, d in dev_rows.items():
        if qid not in rows:
            missing_from_baseline.append({
                "qid": qid,
                "type": d.get("type"),
                "has_partial_evidence": bool(d.get("evidence")),
                "evidence_groups": len(d.get("evidence") or []),
                "reason": "未收录于历史基线文件 evals/results/answer-dev.json（仅收录 dev-001~dev-050）",
            })

    unanswerable_in_baseline = [
        qid for qid in rows if dev_rows.get(qid, {}).get("type") == "unanswerable" or not dev_rows.get(qid, {}).get("evidence")
    ]
    old_refused_answerable = []
    answered_43: list[str] = []
    answered_36_perfect: list[str] = []

    for qid, row in rows.items():
        if qid in unanswerable_in_baseline:
            continue
        sc = scores.get(qid, {})
        if not row.get("found") or not row.get("answer") or sc.get("refused"):
            old_refused_answerable.append(qid)
            continue
        answered_43.append(qid)
        if sc.get("points") == 1.0 and sc.get("supported") == sc.get("claims"):
            answered_36_perfect.append(qid)

    # 通过真实 G1 工作流离线模拟回放逐题测量新旧开关下的 found、回答、报警与模型调用次数
    per_q: dict[str, dict[str, Any]] = {}
    old_ms_total = 0.0
    new_ms_total = 0.0
    for qid in answered_43:
        row = rows[qid]
        wf = _replay_workflow_pair(row.get("question", ""), row.get("answer", ""), row.get("sources", []))
        align = check_conditions(
            row["answer"],
            row.get("sources", []),
            question=row.get("question", ""),
        )
        if wf.get("measured"):
            old_ms_total += wf["old_ms"]
            new_ms_total += wf["new_ms"]
            per_q[qid] = {
                "measured": True,
                "old_found": wf["old_found"],
                "new_found": wf["new_found"],
                "answer_changed": wf["answer_changed"],
                "old_alarm": wf["old_alarm"],
                "new_alarm": wf["new_alarm"],
                "old_issues": wf["old_issues"],
                "new_issues": wf["new_issues"],
                "old_llm_calls": wf["old_llm_calls"],
                "new_llm_calls": wf["new_llm_calls"],
                "align_status": align.status,
                "verified_claims": align.verified_claims,
                "unverified_claims": align.unverified_claims,
                "indeterminate_reasons": list(dict.fromkeys(align.indeterminate_reasons)),
                "points": scores.get(qid, {}).get("points"),
            }
        else:
            per_q[qid] = {
                "measured": False,
                "unmeasured_reason": wf.get("unmeasured_reason", "unknown"),
                "align_status": align.status,
                "points": scores.get(qid, {}).get("points"),
            }

    s43 = _summarize_public_subset(answered_43, per_q)
    s36 = _summarize_public_subset(answered_36_perfect, per_q)
    return {
        "dev_jsonl": str(dev_jsonl),
        "dev_jsonl_sha256": _sha256_short(dev_jsonl),
        "answer_json": str(answer_json),
        "answer_json_sha256": _sha256_short(answer_json),
        "total_dev_jsonl": len(dev_rows),
        "in_baseline_json": len(rows),
        "excluded": {
            "missing_from_baseline": missing_from_baseline,
            "unanswerable_in_baseline": unanswerable_in_baseline,
            "old_refused_answerable": old_refused_answerable,
        },
        "subsets": {
            "old_answered_43": s43,
            "old_perfect_supported_36": s36,
        },
        "timing": {
            "old_ms": round(old_ms_total, 2),
            "new_ms": round(new_ms_total, 2),
            "extra_ms": round(new_ms_total - old_ms_total, 2),
        },
        "extra_llm_calls": s43["extra_llm_calls_total"],
        "per_question": per_q,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="T12 离线开发组、横向表诊断与公开普通开发集对照回放")
    ap.add_argument("--dev-faults", type=Path, default=Path("out/t12-dev/development.json"))
    ap.add_argument("--review-wide", type=Path, default=Path("out/t12-dev/review-wide.json"))
    ap.add_argument("--public-dev", type=Path, default=Path("evals/dev.jsonl"))
    ap.add_argument("--public-answers", type=Path, default=Path("evals/results/answer-dev.json"))
    ap.add_argument("--out", type=Path, default=Path("out/t12-dev/replay-report.json"))
    args = ap.parse_args()

    t12 = run_t12_dev(args.dev_faults)
    wide = run_review_wide(args.review_wide)
    pub = run_public_dev(args.public_dev, args.public_answers)
    report = {"t12_dev": t12, "review_wide_diagnostic": wide, "public_dev": pub}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2))

    tot = t12["totals"]
    print(f"=== T12 开发组 ({tot['total']} 对，不含诊断样例) ===")
    print(
        f"旧版：漏检 {tot['old_miss']}/{tot['total']} ({tot['old_miss_rate']:.1%})，"
        f"误报 {tot['old_fp']}/{tot['total']} ({tot['old_fp_rate']:.1%})，耗时 {tot['old_ms']} ms"
    )
    print(
        f"改进：漏检 {tot['new_miss']}/{tot['total']} ({tot['new_miss_rate']:.1%})，"
        f"目标事实命中 {tot['new_target_alarm']}/{tot['total']}，其他报警 {tot['new_other_alarm_wrong']}，"
        f"误报 {tot['new_fp']}/{tot['total']} ({tot['new_fp_rate']:.1%})，"
        f"净减少漏检 {tot['net_miss_reduced']}，新增错误 {tot['new_errors']}，"
        f"耗时 {tot['new_ms']} ms（+{tot['extra_ms']} ms），新增模型调用 {tot['extra_llm_calls']}"
    )
    print("\n按故障类型明细：")
    for cat, b in t12["by_category"].items():
        print(
            f"  - {cat:26s}: total={b['total']:2d} | "
            f"old_miss={b['old_miss']:2d} ({b['old_miss_rate']:5.1%}) -> "
            f"new_miss={b['new_miss']:2d} ({b['new_miss_rate']:5.1%}) | "
            f"target_hit={b['new_target_alarm']:2d} other_alarm={b['new_other_alarm_wrong']} | "
            f"old_fp={b['old_fp']} -> new_fp={b['new_fp']} | net_reduced={b['net_miss_reduced']}"
        )

    print("\n=== 真实横向表格诊断样例（单独报告，不并入开发组分母） ===")
    for c in wide.get("cases", []):
        print(
            f"  - {c['case']:28s}: old(c={c['old_correct_alarms']}, w={c['old_wrong_alarms']}) -> "
            f"new(c={c['new_correct_alarms']} [{c['new_correct_status']}], "
            f"w={c['new_wrong_alarms']} [{c['new_wrong_status']}], target_hit={c['new_wrong_hits_target_fact']})"
        )

    print("\n=== 公开普通开发集（真实 G1 工作流离线模拟回放，逐题统计） ===")
    s43 = pub["subsets"]["old_answered_43"]
    s36 = pub["subsets"]["old_perfect_supported_36"]
    tm = pub["timing"]
    print(
        f"  43 道历史作答题（已测 {s43['measured_count']} / 未测 {s43['unmeasured_count']}）："
        f"旧报警 {s43['old_alarm_count']} -> 新报警 {s43['new_alarm_count']}，"
        f"逐题新增报警 {s43['added_alarm_count']}，新增误拒 {s43['added_false_refusal_count']}，"
        f"原拒答恢复 {s43['recovered_refusal_count']}，回答变化 {s43['answer_changed_count']}，"
        f"模型调用 {s43['old_llm_calls_total']} -> {s43['new_llm_calls_total']}（+{s43['extra_llm_calls_total']}），"
        f"状态分布 {s43['align_status_counts']}"
    )
    print(
        f"  36 道满分且全支持题（已测 {s36['measured_count']} / 未测 {s36['unmeasured_count']}）："
        f"旧报警 {s36['old_alarm_count']} -> 新报警 {s36['new_alarm_count']}，"
        f"逐题新增报警 {s36['added_alarm_count']}，新增误拒 {s36['added_false_refusal_count']}，"
        f"原拒答恢复 {s36['recovered_refusal_count']}，回答变化 {s36['answer_changed_count']}，"
        f"模型调用 {s36['old_llm_calls_total']} -> {s36['new_llm_calls_total']}（+{s36['extra_llm_calls_total']}），"
        f"状态分布 {s36['align_status_counts']}"
    )
    print(
        f"  未覆盖项：{len(pub['excluded']['missing_from_baseline'])} 题"
        f"（dev-051~dev-055，含部分参考证据，历史 answer-dev.json 未收录）；"
        f"工作流回放耗时：旧版 {tm['old_ms']} ms -> 改进 {tm['new_ms']} ms（+{tm['extra_ms']} ms）"
    )
    print(f"报告已写入：{args.out}")


if __name__ == "__main__":
    main()
