"""S5 正式对照实验准备离线测试（含 Codex 审查全部 P0 反例回归）：
1. G2 8 秒时间预算纯本地探针：区分「仅受时间拦截的有效第 2 轮」vs「调用预算也已耗尽」vs「无可执行工具 / stop」。
2. evals/version_answer.py 与 evals/run_answer.py：生成报错（HTTP 500 等）单列 generation_error，绝不误判为正确拒答。
3. evals/compare_agent.py：
   - 判定前置校验（缺失质量指标、延迟无效、首轮块摘要/改写不一致、报错、版本专项不完整 → INCONCLUSIVE，绝不误判 ADOPT_G2）；
   - 精确按 (round, tool, section_id, chunk_ids) 归因（同文档不同节、多工具单引用、同 citation 扩读、存量缺信息标 unknown）；
   - 跨组要点变化与工具引用贡献分离、设计稿第 9 节 3 种正常判定 + INCONCLUSIVE、已有真实文件冒烟测试。
"""
from __future__ import annotations

import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

import app.agent.graph as graph_mod
import app.agent.run as run_mod
import app.answer as answer_mod
import evals.run_answer as ra
import evals.version_answer as va
from app.agent.graph import answer_agent
from app.agent.tools import ToolCtx, ToolResult
from app.retrieval.hits import Hit
from app.retrieval.pipeline import Result
from app.retrieval.rewrite import Rewrite
from evals.compare_agent import _check_version_suite_integrity, analyze_retry_item, compare_runs, format_report
from evals.run_answer import score_item, summarize
from evals.version_answer import grade_version_case, run_version_answers


def _hit(doc_id: str, text: str, *, sec: str | None = None, chunk_ids: list[str] | None = None) -> Hit:
    sid = sec or f"{doc_id}#h1"
    cids = list(chunk_ids) if chunk_ids is not None else [f"{sid}:0"]
    return Hit(
        chunk_id=cids[0], score=0.8, text=text, lang="en", doc_id=doc_id, title=f"Doc {doc_id}",
        path=["Root", "Sec"], page=1, version=None, effective_from=None, validity="active",
        access="public", source_url=f"https://example.test/{doc_id}", section_id=sid, chunk_ids=cids,
    )


def _ctx(q: str, hits: list[Hit]) -> ToolCtx:
    return ToolCtx(
        conn=None, index=None, get_embedder=lambda: None, model="m",  # type: ignore[arg-type]
        question=q, rewrite=Rewrite(q), context=list(hits), include_private=False, has_vectors=True, versions=False,
    )


def _patch_llm(monkeypatch: pytest.MonkeyPatch, script: list[dict]):
    it = iter(script)
    calls: list[dict] = []

    def fake_chat_json(prompt, **kw):
        calls.append({"prompt": prompt, **kw})
        return next(it)

    monkeypatch.setattr(answer_mod, "has_key", lambda role="answer": True)
    monkeypatch.setattr(answer_mod, "chat_json", fake_chat_json)
    # 同上：graph_mod 绑定的 has_key 不受 answer_mod 属性替换影响，必须单独模拟为有密钥
    monkeypatch.setattr(graph_mod, "has_key", lambda role="answer": True)
    return calls


# ---------- 1. 超时探针：区分仅时间拦截、调用预算耗尽、无可执行工具、stop ----------

def test_g2_time_budget_probe_distinguishes_call_budget_exhausted_and_valid_tools(monkeypatch):
    h1 = _hit("cl-001", "Part 1.")
    h2 = _hit("cl-002", "Part 2.")
    now = {"t": 100.0}
    monkeypatch.setattr(graph_mod, "search_more",
                        lambda ctx, qs, limit=4: ToolResult(hits=[h2], status="ok", info={"ms": 1}))
    read_called = []
    monkeypatch.setattr(graph_mod, "read_section", lambda *a, **kw: read_called.append(True))

    # (a) 有合法第 2 轮工具 + 仍有调用预算（llm_calls=2 < 5）→ would_have_run_round2=True
    calls_a = _patch_llm(monkeypatch, [
        {"sufficiency": "partial", "missing": ["p2"], "missing_core": True, "missing_queries": [],
         "need": [{"tool": "search_more", "query": "p2"}], "found": True, "answer": "Part 1 [1]."},
        {"sufficiency": "partial", "missing": ["p3"], "missing_core": True, "missing_queries": [],
         "need": [{"tool": "read_section", "source": 1}], "found": True, "answer": "Part 1 [1] and Part 2 [2]."},
    ])
    ans_a = answer_agent("Parts?", [h1], _ctx("Parts?", [h1]), started=90.0, time_budget=8.0, clock=lambda: now["t"])
    rt_a = next(t for t in ans_a.verify["trace"] if t.get("stop_reason") == "time")
    assert len(calls_a) == 2 and read_called == []
    assert rt_a["has_valid_round2_tools"] is True
    assert rt_a["has_call_budget"] is True
    assert rt_a["remaining_llm_calls"] == 3
    assert rt_a["would_have_run_round2"] is True
    assert rt_a["blocked_tools"] == ["read_section"]
    # 同步检查 tool_calls 记录了不带原文的 added_evidence
    assert ans_a.verify["tool_calls"][0]["added_evidence"] == [
        {"doc_id": "cl-002", "section_id": "cl-002#h1", "chunk_ids": ["cl-002#h1:0"]}
    ]

    # (b) 有合法第 2 轮工具，但调用预算已满 5 次（initial_llm_calls=3 + 2 次生成 = 5）→ 不算仅受时间拦截！
    _patch_llm(monkeypatch, [
        {"sufficiency": "partial", "missing": ["p2"], "missing_core": True, "missing_queries": [],
         "need": [{"tool": "search_more", "query": "p2"}], "found": True, "answer": "Part 1 [1]."},
        {"sufficiency": "partial", "missing": ["p3"], "missing_core": True, "missing_queries": [],
         "need": [{"tool": "read_section", "source": 1}], "found": True, "answer": "Part 1 [1] and Part 2 [2]."},
    ])
    ans_b = answer_agent(
        "Parts?", [h1], _ctx("Parts?", [h1]),
        initial_llm_calls=3, started=90.0, time_budget=8.0, clock=lambda: now["t"],
    )
    rt_b = next(t for t in ans_b.verify["trace"] if t.get("stop_reason") == "time")
    assert rt_b["has_valid_round2_tools"] is True
    assert rt_b["has_call_budget"] is False
    assert rt_b["remaining_llm_calls"] == 0
    assert rt_b["would_have_run_round2"] is False

    # (c) 重复申请第 1 轮已用工具类型 search_more → has_valid_round2_tools=False
    _patch_llm(monkeypatch, [
        {"sufficiency": "partial", "missing": ["p2"], "missing_core": True, "missing_queries": [],
         "need": [{"tool": "search_more", "query": "p2"}], "found": True, "answer": "Part 1 [1]."},
        {"sufficiency": "partial", "missing": ["p3"], "missing_core": True, "missing_queries": [],
         "need": [{"tool": "search_more", "query": "p3"}], "found": True, "answer": "Part 1 [1] and Part 2 [2]."},
    ])
    ans_c = answer_agent("Parts?", [h1], _ctx("Parts?", [h1]), started=90.0, time_budget=8.0, clock=lambda: now["t"])
    rt_c = next(t for t in ans_c.verify["trace"] if t.get("stop_reason") == "time")
    assert rt_c["has_valid_round2_tools"] is False
    assert rt_c["would_have_run_round2"] is False
    assert any(r["reason"] == "tool_type_used_in_prev_round" for r in rt_c["blocked_rejected"])

    # (d) 模型已提出 stop → blocked_stop_tool=True, would_have_run_round2=False
    _patch_llm(monkeypatch, [
        {"sufficiency": "partial", "missing": ["p2"], "missing_core": True, "missing_queries": [],
         "need": [{"tool": "search_more", "query": "p2"}], "found": True, "answer": "Part 1 [1]."},
        {"sufficiency": "partial", "missing": ["p3"], "missing_core": True, "missing_queries": [],
         "need": [{"tool": "stop", "reason": "not_in_documents"}], "found": True, "answer": "Part 1 [1] and Part 2 [2]."},
    ])
    ans_d = answer_agent("Parts?", [h1], _ctx("Parts?", [h1]), started=90.0, time_budget=8.0, clock=lambda: now["t"])
    rt_d = next(t for t in ans_d.verify["trace"] if t.get("stop_reason") == "time")
    assert rt_d["blocked_stop_tool"] is True and rt_d["would_have_run_round2"] is False


# ---------- 2. P0 回归：版本专项与普通回答评测区分接口报错 vs 正常拒答 ----------

def test_grade_version_case_separates_generation_error_from_normal_refusal():
    """Codex P0 反例：applicable=[] 且 found=False 但 error='HTTP 500' 必须判 generation_error (passed=False)。"""
    case_empty = {
        "id": "vp-03", "family": "covid-rentree", "as_of": "2026-12-11",
        "status": {"cl-106": "expired", "cl-109": "other_year"}, "applicable": [],
    }
    # 接口报错：绝不计为正确拒答
    g_err = grade_version_case(case_empty, {"found": False, "error": "HTTP 500", "sources": [], "verify": {}})
    assert g_err["outcome"] == "generation_error" and g_err["passed"] is False

    # 正常拒答（无报错）：判 correct_no_applicable
    g_ok_ref = grade_version_case(case_empty, {"found": False, "error": None, "sources": [], "verify": {}})
    assert g_ok_ref["outcome"] == "correct_no_applicable" and g_ok_ref["passed"] is True

    # 用过期版作答：判 wrong_version
    g_exp = grade_version_case(case_empty, {"found": True, "error": None, "sources": [{"doc_id": "cl-109"}], "verify": {}})
    assert g_exp["outcome"] == "wrong_version" and g_exp["passed"] is False

    # 有适用版本的正常/误引/未引/报错/并行澄清
    case_std = {
        "id": "vd-03", "family": "cl-fact-sheet", "as_of": "2026-12-11",
        "status": {"cl-151": "superseded", "cl-152": "current", "cl-002": "other_year"}, "applicable": ["cl-152"],
    }
    assert grade_version_case(case_std, {"found": False, "error": "ReadTimeout", "sources": [], "verify": {}})["outcome"] == "generation_error"
    g_ok = grade_version_case(case_std, {"found": True, "error": None, "sources": [{"doc_id": "cl-152"}],
                                         "verify": {"tool_calls": [{"tool": "lookup_versions", "status": "ok"}]}})
    assert g_ok["outcome"] == "correct_version" and g_ok["passed"] is True and g_ok["used_lookup_versions"] is True
    assert grade_version_case(case_std, {"found": True, "error": None, "sources": [{"doc_id": "cl-002"}], "verify": {}})["outcome"] == "wrong_version"
    assert grade_version_case(case_std, {"found": True, "error": None, "sources": [{"doc_id": "cl-050"}], "verify": {}})["outcome"] == "uncited"

    case_par = {
        "id": "vpar-1", "family": "cohort", "as_of": "2026-12-11",
        "status": {"cl-201": "parallel", "cl-202": "parallel"}, "applicable": ["cl-201", "cl-202"],
    }
    assert grade_version_case(case_par, {"found": True, "error": None, "sources": [{"doc_id": "cl-201"}],
                                         "verify": {"needs_clarification": True}})["passed"] is True
    assert grade_version_case(case_par, {"found": False, "error": "HTTP 502", "sources": [],
                                         "verify": {"needs_clarification": False}})["outcome"] == "generation_error"


def test_run_answer_score_item_and_summarize_separate_generation_errors():
    """普通回答评测同样不得把生成报错计入正确拒答或误拒，单列 n_generation_errors。"""
    it_ans = {"id": "a1", "answerable": True, "answer_points": ["p1"],
              "evidence": [[{"doc_id": "cl-001", "quote": "foo"}]]}
    it_none = {"id": "u1", "answerable": False, "answer_points": [], "evidence": []}
    s_ans_err = score_item(it_ans, {"found": False, "error": "HTTP 500", "sources": []})
    s_none_err = score_item(it_none, {"found": False, "error": "HTTP 500", "sources": []})
    assert s_ans_err == {"refused": False, "generation_error": True}
    assert s_none_err == {"refused": False, "generation_error": True}

    summ = summarize([it_ans, it_none], {"a1": s_ans_err, "u1": s_none_err}, [1.0, 1.0])
    assert summ["n_generation_errors"] == 2
    assert summ["refusal_rate"] is None
    assert summ["false_refusal_rate"] is None
    assert summ["point_coverage"] is None


def test_run_version_answers_mock_b0_and_g2_no_judge(monkeypatch):
    case = {
        "id": "vd-03", "family": "cl-fact-sheet", "as_of": "2026-12-11",
        "question": "In the 2025-26 academic year, how many labs?",
        "status": {"cl-152": "current", "cl-002": "other_year"}, "applicable": ["cl-152"],
    }
    h_old = _hit("cl-002", "In 2026-27 there are 7 labs.")
    h_app = _hit("cl-152", "In 2025-26 there were 6 labs.")

    class _Emb:
        def encode(self, xs):
            return [[0.0]] * len(xs)

    monkeypatch.setattr(va, "connect", lambda: nullcontext(object()))
    monkeypatch.setattr(va, "doc_sections", lambda conn: {})
    monkeypatch.setattr(va, "dev_used_docs", lambda *a, **kw: set())
    monkeypatch.setattr(va, "overlap_pairs", lambda conn: set())
    monkeypatch.setattr(va, "load", lambda *a, **kw: [])
    monkeypatch.setattr(va, "pool", lambda *a, **kw: {"public": set(), "private": set()})
    monkeypatch.setattr(va, "load_meta", lambda conn, priv: {
        "cl-002": SimpleNamespace(family_id="cl-fact-sheet", access="public"),
        "cl-152": SimpleNamespace(family_id="cl-fact-sheet", access="public"),
    })
    monkeypatch.setattr(va, "build_index", lambda conn, priv: object())
    monkeypatch.setattr(va, "get_embedder", lambda m: _Emb())
    monkeypatch.setattr(va, "load_cache", lambda priv: {case["question"]: {"variants": ["labs 2025-26"], "source": "llm"}})
    monkeypatch.setattr(va, "save_cache", lambda cache, priv: None)
    monkeypatch.setattr(run_mod, "retrieve", lambda *a, **kw: Result([h_old], "hybrid", kw["rw"]))
    monkeypatch.setattr(graph_mod, "versions_for",
                        lambda ctx, hit, ay: ToolResult(hits=[h_app], note="适用版本：cl-152", status="ok", info={"ms": 2}))

    _patch_llm(monkeypatch, [
        {"sufficiency": "full", "missing": [], "missing_core": False, "missing_queries": [],
         "found": True, "answer": "There are 7 labs [1]."},
    ])
    rows_b0, g_b0, s_b0 = run_version_answers([case], private=False, engine="legacy", versions=False)
    assert g_b0["vd-03"]["outcome"] == "wrong_version" and s_b0["generation_error_count"] == 0
    assert rows_b0["vd-03"]["first_hits_sha256"] and rows_b0["vd-03"]["rewrite_digest"]["source"] == "llm"

    _patch_llm(monkeypatch, [
        {"sufficiency": "partial", "missing": ["2025-26"], "missing_core": True, "missing_queries": [],
         "need": [{"tool": "lookup_versions", "source": 1, "academic_year": "2025-26"}],
         "found": True, "answer": "2026-27 has 7 labs [1]."},
        {"sufficiency": "full", "missing": [], "missing_core": False, "missing_queries": [], "need": [],
         "found": True, "answer": "In the 2025-26 academic year there were 6 labs [2]."},
    ])
    _, g_g2, s_g2 = run_version_answers([case], private=False, engine="agent", versions=False)
    assert g_g2["vd-03"]["outcome"] == "correct_version" and s_g2["applicable_cited_count"] == 1
    assert s_g2["lookup_versions_cases"] == 1 and "judge" not in s_g2["cost"]


# ---------- 3. P0 回归：证据与工具贡献精确归因（区分同文档不同节、多工具单引用、扩读、unknown） ----------

def test_analyze_retry_item_exact_attribution_and_codex_counterexamples():
    # (a) Codex 反例：首轮 docA#h1，第 2 轮 read_section 扩读同文档 docA#h2，最终只引用 docA#h1 → 不算新增引用！
    row_same_doc_diff_sec = {
        "retrieved": ["[docA · H1]"],
        "first_hits_meta": [{"doc_id": "docA", "section_id": "docA#h1", "chunk_ids": ["docA#h1:0"]}],
        "sources": [{"doc_id": "docA", "section_id": "docA#h1", "chunk_ids": ["docA#h1:0"], "citation": "[docA · H1]"}],
        "verify": {
            "engine": "agent", "sufficiency": "partial", "sufficiency_after": "partial", "rounds": 2,
            "tool_calls": [
                {"round": 1, "tool": "search_more", "status": "ok", "added": 1,
                 "added_evidence": [{"doc_id": "docA", "section_id": "docA#h2", "chunk_ids": ["docA#h2:0"]}]},
                {"round": 2, "tool": "read_section", "status": "ok", "added": 1,
                 "args": {"source": 2, "section_id": "docA#h2"},
                 "added_evidence": [{"doc_id": "docA", "section_id": "docA#h2",
                                     "chunk_ids": ["docA#h2:0", "docA#h2:1"], "new_chunk_ids": ["docA#h2:1"]}]},
            ],
        },
    }
    r_a = analyze_retry_item(row_same_doc_diff_sec)
    assert r_a["attribution_status"] == "exact"
    assert r_a["new_evidence_cited"] is False
    assert r_a["attributed_tools"] == []
    assert r_a["ineffective_retry"] is True

    # (b) 同题两工具（search_more 补 docB，lookup_versions 补 docC），最终只引 docC → 仅归功于 lookup_versions！
    row_multi_tool = {
        "retrieved": ["[docA · H1]"],
        "first_hits_meta": [{"doc_id": "docA", "section_id": "docA#h1", "chunk_ids": ["docA#h1:0"]}],
        "sources": [{"doc_id": "docC", "section_id": "docC#h1", "chunk_ids": ["docC#h1:0"], "citation": "[docC · H1]"}],
        "verify": {
            "engine": "agent", "sufficiency": "partial", "sufficiency_after": "full", "rounds": 1,
            "tool_calls": [
                {"round": 1, "tool": "search_more", "status": "ok", "added": 1,
                 "added_evidence": [{"doc_id": "docB", "section_id": "docB#h1", "chunk_ids": ["docB#h1:0"]}]},
                {"round": 1, "tool": "lookup_versions", "status": "ok", "added": 1,
                 "added_evidence": [{"doc_id": "docC", "section_id": "docC#h1", "chunk_ids": ["docC#h1:0"]}]},
            ],
        },
    }
    r_b = analyze_retry_item(row_multi_tool)
    assert r_b["attribution_status"] == "exact"
    assert r_b["new_evidence_cited"] is True
    assert r_b["attributed_tools"] == [{"round": 1, "tool": "lookup_versions"}]

    # (c) 同 citation 扩读（docA#h1:0 → [docA#h1:0, docA#h1:1]）最终被引用 → 精确归功于 (1, read_section)
    row_expanded = {
        "retrieved": ["[docA · H1]"],
        "first_hits_meta": [{"doc_id": "docA", "section_id": "docA#h1", "chunk_ids": ["docA#h1:0"]}],
        "sources": [{"doc_id": "docA", "section_id": "docA#h1", "chunk_ids": ["docA#h1:0", "docA#h1:1"],
                     "citation": "[docA · H1]"}],
        "verify": {
            "engine": "agent", "sufficiency": "partial", "sufficiency_after": "partial", "rounds": 1,
            "tool_calls": [
                {"round": 1, "tool": "read_section", "status": "ok", "added": 1,
                 "args": {"source": 1, "section_id": "docA#h1"},
                 "added_evidence": [{"doc_id": "docA", "section_id": "docA#h1",
                                     "chunk_ids": ["docA#h1:0", "docA#h1:1"], "new_chunk_ids": ["docA#h1:1"]}]},
            ],
        },
    }
    r_c = analyze_retry_item(row_expanded)
    assert r_c["attribution_status"] == "exact"
    assert r_c["new_evidence_cited"] is True
    assert r_c["attributed_tools"] == [{"round": 1, "tool": "read_section"}]
    assert r_c["ineffective_retry"] is False

    # (d) 存量旧日志缺少结构化标识（read_section 无 added_evidence 或多工具并发）→ 标 unknown，不虚构归因
    row_legacy_rs = {
        "retrieved": ["[docA · H1]"],
        "sources": [{"doc_id": "docA", "citation": "[docA · H1]"}],
        "verify": {
            "engine": "agent", "sufficiency": "partial", "sufficiency_after": "partial", "rounds": 1,
            "tool_calls": [{"round": 1, "tool": "read_section", "status": "ok", "added": 1, "args": {"source": 1}}],
        },
    }
    r_d = analyze_retry_item(row_legacy_rs)
    assert r_d["attribution_status"] == "unknown" and r_d["new_evidence_cited"] is None and r_d["tool_attribution_unknown"] is True

    row_legacy_multi = {
        "retrieved": ["[docA · H1]"],
        "sources": [{"doc_id": "docB", "citation": "[docB · H1]"}],
        "verify": {
            "engine": "agent", "sufficiency": "partial", "sufficiency_after": "full", "rounds": 1,
            "tool_calls": [
                {"round": 1, "tool": "search_more", "status": "ok", "added": 2},
                {"round": 1, "tool": "lookup_versions", "status": "ok", "added": 1},
            ],
        },
    }
    r_e = analyze_retry_item(row_legacy_multi)
    assert r_e["attribution_status"] == "unknown" and r_e["attributed_tools"] == [] and r_e["tool_attribution_unknown"] is True


# ---------- 4. P0 回归：判定前置校验拦截缺失/不可比数据 + 正常判定 ----------

def _mk_run(rows: dict, scores: dict, summary_overrides: dict) -> dict:
    base_summary = {
        "engine": "legacy", "version_rules": False,
        "false_refusal_rate": 0.0, "miss_refusal_rate": 0.0, "refusal_rate": 1.0,
        "n_unstated_missing": 0, "n_generation_errors": 0, "n_judge_failed": 0,
        "evidence_cited": 0.8, "citation_precision": 0.96, "uncited_claim_rate": 0.02, "point_coverage": 0.70,
        "ungrounded_claim_rate": 0.01, "ungrounded_claim_rate_unanswerable": 0.0, "n_ungrounded_answers": 0,
        "latency_p50": 5.0, "latency_p95": 10.0, "latency_mean": 5.5, "latency_no_rewrite_p95": 8.5,
        "llm_calls_mean": 2.5, "latency_valid": True, "latency_with_rewrite": True,
        "llm": {"answer": {"provider": "deepseek", "model": "deepseek-flash", "thinking": "default"}},
        "cost": {"total": {"cost": 1.0, "saved": 0.0}},
    }
    base_summary.update(summary_overrides)
    return {"summary": base_summary, "scores": scores, "rows": rows}


def test_compare_agent_codex_p0_missing_metrics_and_invalid_latency_blocks_adopt_g2():
    """Codex P0 反例：质量指标与均次均缺失、latency_valid=False、仅版本专项多 2 题 → 必须返回 INCONCLUSIVE！"""
    row_b0 = {
        "retrieved": ["[cl-001 · S1]"],
        "first_hits_meta": [{"doc_id": "cl-001", "section_id": "cl-001#h1", "chunk_ids": ["cl-001#h1:0"]}],
        "first_hits_sha256": "aaa", "rewrite_digest": {"source": "llm", "queries_sha256": "rw1"},
        "sources": [], "found": True, "as_of": None, "llm_calls": 2, "verify": {"retrieval_retry": False},
    }
    row_g2 = dict(row_b0, verify={"engine": "agent", "sufficiency": "full", "rounds": 0, "llm_calls": 2,
                                  "stop_reason": "full", "tool_calls": [], "trace": []})
    b0 = _mk_run({"q1": row_b0}, {"q1": {"refused": False}}, {
        "engine": "legacy", "point_coverage": None, "citation_precision": None, "ungrounded_claim_rate": None,
        "miss_refusal_rate": None, "false_refusal_rate": None, "llm_calls_mean": None, "latency_valid": False,
    })
    g2 = _mk_run({"q1": row_g2}, {"q1": {"refused": False}}, {
        "engine": "agent", "point_coverage": None, "citation_precision": None, "ungrounded_claim_rate": None,
        "miss_refusal_rate": None, "false_refusal_rate": None, "llm_calls_mean": None, "latency_valid": False,
    })
    b0_ver = {"summary": {"engine": "legacy", "version_rules": False, "applicable_cited_count": 0},
              "grades": {"v1": {"outcome": "wrong_version", "cited_applicable": [], "cited_wrong": ["a"], "used_lookup_versions": False, "needs_clarification": False},
                         "v2": {"outcome": "wrong_version", "cited_applicable": [], "cited_wrong": ["b"], "used_lookup_versions": False, "needs_clarification": False}}}
    g2_ver = {"summary": {"engine": "agent", "version_rules": False, "applicable_cited_count": 2},
              "grades": {"v1": {"outcome": "correct_version", "cited_applicable": ["a1"], "cited_wrong": [], "used_lookup_versions": True, "needs_clarification": False},
                         "v2": {"outcome": "correct_version", "cited_applicable": ["b1"], "cited_wrong": [], "used_lookup_versions": True, "needs_clarification": False}}}

    rep = compare_runs(b0, g2, b0_ver=b0_ver, g2_ver=g2_ver)
    ad = rep["adoption"]
    assert ad["verdict"] == "INCONCLUSIVE"
    assert ad["review_required"] is True
    assert any(b.startswith("missing_core_metrics_b0") for b in ad["blockers"])
    assert any(b.startswith("latency_invalid") for b in ad["blockers"])
    assert ad["rules"]["rule1_quality"]["pass"] is False
    assert ad["rules"]["rule2_faithfulness"]["pass"] is False
    assert ad["rules"]["rule4_calls_and_latency"]["pass"] is False


def test_compare_agent_detects_first_hits_sha_rewrite_and_error_blockers():
    """同 citation 不同 chunk_ids 摘要、改写不一致、生成报错、评判失败、版本专项单边缺失均阻断自动采用。"""
    base_b0_row = {
        "retrieved": ["[cl-001 · S1]"],
        "first_hits_meta": [{"doc_id": "cl-001", "section_id": "cl-001#h1", "chunk_ids": ["cl-001#h1:0"]}],
        "first_hits_sha256": "hash_chunk_0", "rewrite_digest": {"source": "llm", "queries_sha256": "rw_a"},
        "sources": [{"doc_id": "cl-001", "section_id": "cl-001#h1", "chunk_ids": ["cl-001#h1:0"], "citation": "[cl-001 · S1]"}],
        "found": True, "as_of": None, "llm_calls": 2, "verify": {"retrieval_retry": False},
    }
    diff_g2_row = dict(
        base_b0_row,
        first_hits_meta=[{"doc_id": "cl-001", "section_id": "cl-001#h1", "chunk_ids": ["cl-001#h1:9"]}],
        first_hits_sha256="hash_chunk_9",  # citation 相同但 chunk_ids 不同！
        rewrite_digest={"source": "llm", "queries_sha256": "rw_b"},
        error="HTTP 500",
        verify={"engine": "agent", "sufficiency": "full", "rounds": 0, "llm_calls": 2, "stop_reason": "full",
                "tool_calls": [], "trace": []},
    )
    b0 = _mk_run({"q1": base_b0_row}, {"q1": {"refused": False, "points": 0.5, "judge_failed": True}}, {"engine": "legacy", "n_judge_failed": 1})
    g2 = _mk_run({"q1": diff_g2_row}, {"q1": {"refused": False, "generation_error": True}}, {"engine": "agent", "n_generation_errors": 1})
    rep = compare_runs(b0, g2, b0_ver={"summary": {}, "grades": {"v1": {}}}, g2_ver=None)
    blockers = rep["adoption"]["blockers"]
    assert rep["adoption"]["verdict"] == "INCONCLUSIVE"
    assert any(b.startswith("first_hits_mismatch") for b in blockers)
    assert any(b.startswith("rewrite_mismatch") for b in blockers)
    assert any(b.startswith("g2_generation_errors") for b in blockers)
    assert any(b.startswith("b0_judge_failures") for b in blockers)
    assert "version_suite_one_sided_missing" in blockers


def test_compare_agent_complete_valid_runs_yield_adopt_keep_g1_and_reject():
    """数据完整可比时，4 条门槛按设计稿第 9 节正常产出 ADOPT_G2 / KEEP_G1_ONLY / REJECT_G2_INVESTIGATE，
    并准确统计超时分桶与跨组要点分离。"""
    dev_items = [
        {"id": "q1", "type": "fact", "answerable": True, "evidence": [[{"doc_id": "cl-001", "quote": "a"}]]},
        {"id": "q2", "type": "unanswerable", "answerable": False, "evidence": []},
        {"id": "q3", "type": "multi_hop", "answerable": True, "evidence": [[{"doc_id": "cl-002", "quote": "b"}]]},
        {"id": "dev-v01", "type": "version", "answerable": True, "evidence": [[{"doc_id": "cl-152", "quote": "c"}]]},
    ]
    def r1_meta(doc, sec, cid):
        return [{"doc_id": doc, "section_id": sec, "chunk_ids": [cid]}]

    b0_rows = {
        "q1": {"retrieved": ["[cl-001 · S1]"], "first_hits_meta": r1_meta("cl-001", "cl-001#h1", "cl-001#h1:0"),
               "first_hits_sha256": "h1", "rewrite_digest": {"queries_sha256": "r1"},
               "sources": [{"doc_id": "cl-001", "section_id": "cl-001#h1", "chunk_ids": ["cl-001#h1:0"], "citation": "[cl-001 · S1]"}],
               "found": True, "as_of": None, "llm_calls": 3, "verify": {"sufficiency": "partial", "sufficiency_after": "partial", "retrieval_retry": True, "retry_added": 4}},
        "q2": {"retrieved": ["[cl-010 · S1]"], "first_hits_meta": r1_meta("cl-010", "cl-010#h1", "cl-010#h1:0"),
               "first_hits_sha256": "h2", "rewrite_digest": {"queries_sha256": "r2"},
               "sources": [], "found": False, "as_of": None, "llm_calls": 3,
               "verify": {"sufficiency": "none", "sufficiency_after": "none", "retrieval_retry": True, "retry_added": 4}},
        "q3": {"retrieved": ["[cl-002 · S1]"], "first_hits_meta": r1_meta("cl-002", "cl-002#h1", "cl-002#h1:0"),
               "first_hits_sha256": "h3", "rewrite_digest": {"queries_sha256": "r3"},
               "sources": [{"doc_id": "cl-002", "section_id": "cl-002#h1", "chunk_ids": ["cl-002#h1:0"], "citation": "[cl-002 · S1]"}],
               "found": True, "as_of": None, "llm_calls": 3, "verify": {"sufficiency": "partial", "sufficiency_after": "partial", "retrieval_retry": True, "retry_added": 3}},
        "dev-v01": {"retrieved": ["[cl-002 · V]"], "first_hits_meta": r1_meta("cl-002", "cl-002#h1", "cl-002#h1:0"),
                    "first_hits_sha256": "h4", "rewrite_digest": {"queries_sha256": "r4"},
                    "sources": [{"doc_id": "cl-002", "section_id": "cl-002#h1", "chunk_ids": ["cl-002#h1:0"], "citation": "[cl-002 · V]"}],
                    "found": True, "as_of": "2026-12-11", "llm_calls": 2, "verify": {"sufficiency": "full", "retrieval_retry": False}},
    }
    b0_scores = {
        "q1": {"refused": False, "points": 0.5, "evidence_cited": 0.5},
        "q2": {"refused": True, "leaked": False},
        "q3": {"refused": False, "points": 0.5, "evidence_cited": 0.5},
        "dev-v01": {"refused": False, "points": 0.5, "evidence_cited": 0.0},
    }

    g2_rows = {
        # q1: read_section 扩读被引用；且超时但调用预算也已耗尽（归入 also_out_of_call_budget 而非 blocked_by_time_only）
        "q1": {"retrieved": ["[cl-001 · S1]"], "first_hits_meta": r1_meta("cl-001", "cl-001#h1", "cl-001#h1:0"),
               "first_hits_sha256": "h1", "rewrite_digest": {"queries_sha256": "r1"},
               "sources": [{"doc_id": "cl-001", "section_id": "cl-001#h1", "chunk_ids": ["cl-001#h1:0", "cl-001#h1:1"], "citation": "[cl-001 · S1]"}],
               "found": True, "as_of": None, "llm_calls": 5,
               "verify": {"engine": "agent", "sufficiency": "partial", "sufficiency_after": "partial", "rounds": 1, "llm_calls": 5,
                          "stop_reason": "time",
                          "tool_calls": [{"round": 1, "tool": "read_section", "status": "ok", "added": 1,
                                          "args": {"source": 1, "section_id": "cl-001#h1"},
                                          "added_evidence": [{"doc_id": "cl-001", "section_id": "cl-001#h1",
                                                              "chunk_ids": ["cl-001#h1:0", "cl-001#h1:1"], "new_chunk_ids": ["cl-001#h1:1"]}]}],
                          "trace": [{"node": "route", "round": 1, "decision": "stop", "stop_reason": "time",
                                     "has_valid_round2_tools": True, "has_call_budget": False, "remaining_llm_calls": 0,
                                     "would_have_run_round2": False, "blocked_tools": ["search_more"]}]}},
        "q2": {"retrieved": ["[cl-010 · S1]"], "first_hits_meta": r1_meta("cl-010", "cl-010#h1", "cl-010#h1:0"),
               "first_hits_sha256": "h2", "rewrite_digest": {"queries_sha256": "r2"},
               "sources": [], "found": False, "as_of": None, "llm_calls": 2,
               "verify": {"engine": "agent", "sufficiency": "none", "rounds": 0, "llm_calls": 2, "stop_reason": "stop_tool",
                          "tool_calls": [], "trace": [{"node": "route", "round": 0, "decision": "stop", "stop_reason": "stop_tool"}]}},
        # q3: 第 2 轮补到 cl-009 并引用，要点从 0.5 -> 1.0
        "q3": {"retrieved": ["[cl-002 · S1]"], "first_hits_meta": r1_meta("cl-002", "cl-002#h1", "cl-002#h1:0"),
               "first_hits_sha256": "h3", "rewrite_digest": {"queries_sha256": "r3"},
               "sources": [{"doc_id": "cl-002", "section_id": "cl-002#h1", "chunk_ids": ["cl-002#h1:0"], "citation": "[cl-002 · S1]"},
                           {"doc_id": "cl-009", "section_id": "cl-009#h2", "chunk_ids": ["cl-009#h2:0"], "citation": "[cl-009 · S2]"}],
               "found": True, "as_of": None, "llm_calls": 4,
               "verify": {"engine": "agent", "sufficiency": "partial", "sufficiency_after": "full", "rounds": 2, "llm_calls": 4, "stop_reason": "full",
                          "tool_calls": [{"round": 1, "tool": "search_more", "status": "ok", "added": 1,
                                          "added_evidence": [{"doc_id": "cl-008", "section_id": "cl-008#h1", "chunk_ids": ["cl-008#h1:0"]}]},
                                         {"round": 2, "tool": "lookup_versions", "status": "ok", "added": 1,
                                          "added_evidence": [{"doc_id": "cl-009", "section_id": "cl-009#h2", "chunk_ids": ["cl-009#h2:0"]}]}],
                          "trace": []}},
        # dev-v01: 未调工具但要点 0.5 -> 1.0 → 归入 points_improved_without_tool_citation_ids！
        "dev-v01": {"retrieved": ["[cl-002 · V]"], "first_hits_meta": r1_meta("cl-002", "cl-002#h1", "cl-002#h1:0"),
                    "first_hits_sha256": "h4", "rewrite_digest": {"queries_sha256": "r4"},
                    "sources": [{"doc_id": "cl-002", "section_id": "cl-002#h1", "chunk_ids": ["cl-002#h1:0"], "citation": "[cl-002 · V]"}],
                    "found": True, "as_of": "2026-12-11", "llm_calls": 2,
                    "verify": {"engine": "agent", "sufficiency": "full", "rounds": 0, "llm_calls": 2, "stop_reason": "full",
                               "tool_calls": [], "trace": []}},
    }
    g2_scores = {
        "q1": {"refused": False, "points": 1.0, "evidence_cited": 1.0},
        "q2": {"refused": True, "leaked": False},
        "q3": {"refused": False, "points": 1.0, "evidence_cited": 1.0},
        "dev-v01": {"refused": False, "points": 1.0, "evidence_cited": 0.0},
    }

    b0 = _mk_run(b0_rows, b0_scores, {"engine": "legacy", "point_coverage": 0.5, "latency_p95": 11.0, "llm_calls_mean": 3.25})
    g2 = _mk_run(g2_rows, g2_scores, {"engine": "agent", "point_coverage": 1.0, "latency_p95": 9.5, "llm_calls_mean": 3.25})

    rep = compare_runs(b0, g2, dev_items=dev_items)
    assert rep["adoption"]["verdict"] == "ADOPT_G2"
    assert rep["adoption"]["blockers"] == []
    # q3 第 1 轮 search_more 未被引用，第 2 轮 lookup_versions 被引用：互不串台
    assert rep["agent_behavior"]["tool_cited_by_round"] == {"r1:read_section": ["q1"], "r2:lookup_versions": ["q3"]}
    assert rep["agent_behavior"]["time_blocked"]["blocked_by_time_only"] == []
    assert rep["agent_behavior"]["time_blocked"]["also_out_of_call_budget"] == ["q1"]
    # 跨组要点改善与工具引用贡献严格分离
    assert rep["funnel"]["g2"]["L4_points_improved_with_tool_citation_ids"] == ["q1", "q3"]
    assert rep["funnel"]["g2"]["points_improved_without_tool_citation_ids"] == ["dev-v01"]
    assert "ADOPT_G2" in format_report(rep)

    # KEEP_G1_ONLY：完整可比、质量/忠实/成本达标，但 3a 与 3b 均不满足
    g2_no_gain = _mk_run(g2_rows, g2_scores, {"engine": "agent", "point_coverage": 0.5, "latency_p95": 12.0, "llm_calls_mean": 3.25})
    assert compare_runs(b0, g2_no_gain, dev_items=dev_items)["adoption"]["verdict"] == "KEEP_G1_ONLY"

    # REJECT_G2_INVESTIGATE：完整可比，但要点覆盖跌超 0.02
    g2_bad = _mk_run(g2_rows, g2_scores, {"engine": "agent", "point_coverage": 0.40, "latency_p95": 9.5, "llm_calls_mean": 3.0})
    assert compare_runs(b0, g2_bad, dev_items=dev_items)["adoption"]["verdict"] == "REJECT_G2_INVESTIGATE"


def test_compare_agent_smoke_on_saved_quick_results_flags_incomparable():
    """已有千问快速集 B0/G2（2 题首轮检索不同且 B0 不含改写耗时）必须被前置校验标为 INCONCLUSIVE 而非误判通过。"""
    res_dir = Path("evals/private/results")
    p_b0 = res_dir / "answer-dev-quick-dev-ans-nothink.json"
    p_g2 = res_dir / "answer-dev-quick-dev-g2-timing.json"
    if not (p_b0.exists() and p_g2.exists()):
        pytest.skip("本地未保存快速集对照文件")
    rep = compare_runs(json.loads(p_b0.read_text()), json.loads(p_g2.read_text()))
    assert rep["adoption"]["verdict"] == "INCONCLUSIVE"
    assert rep["adoption"]["review_required"] is True
    assert any(b.startswith("first_hits_mismatch") for b in rep["adoption"]["blockers"])
    assert any(b.startswith("latency_missing_rewrite") for b in rep["adoption"]["blockers"])
    assert rep["agent_behavior"]["time_blocked"]["unknown_legacy_trace"] == ["dev-020", "dev-039", "dev-055", "dev-v02"]


# ---------- 5. P0 回归：命令行入口遇生成报错仍正常落盘 & 版本专项全维度可比性校验 ----------

def test_run_answer_and_version_answer_main_save_json_on_generation_errors(monkeypatch, tmp_path):
    """Codex P0-1 复现回归：有依据题与应拒答题均发生生成报错时，run_answer.main 不抛 KeyError 且完整落盘。"""
    items = [
        {"id": "dev-a1", "type": "fact", "answerable": True, "reviewed": True,
         "question": "CVEC?", "answer_points": ["105"], "evidence": [[{"doc_id": "cl-070", "quote": "105"}]]},
        {"id": "dev-u1", "type": "unanswerable", "answerable": False, "reviewed": True,
         "question": "Hotpot?", "answer_points": [], "evidence": []},
    ]
    fake_rows = {
        "dev-a1": {"question": "CVEC?", "answer": "", "found": False, "warnings": [], "error": "HTTP 500",
                   "sources": [], "retrieved": [], "uncited_context": [], "verify": {}, "llm_calls": 1,
                   "usage_rewrite": [], "usage_answer": [{"role": "answer", "error": "HTTPStatusError"}],
                   "latency": {"retrieve": 0.1, "generate": 0.5}},
        "dev-u1": {"question": "Hotpot?", "answer": "", "found": False, "warnings": [], "error": "ReadTimeout",
                   "sources": [], "retrieved": [], "uncited_context": [], "verify": {}, "llm_calls": 1,
                   "usage_rewrite": [], "usage_answer": [{"role": "answer", "error": "ReadTimeout"}],
                   "latency": {"retrieve": 0.1, "generate": 0.5}},
    }

    monkeypatch.setattr(ra, "load", lambda split, priv: items)
    monkeypatch.setattr(ra, "results_dir", lambda priv: tmp_path)
    monkeypatch.setattr(ra, "load_cache", lambda priv: {})
    monkeypatch.setattr(ra, "run_generation", lambda *a, **kw: fake_rows)
    monkeypatch.setattr(ra, "use_cache", lambda folder, roles: nullcontext(None))
    monkeypatch.setattr(ra.runopts, "confirm_budget", lambda total, args: None)
    monkeypatch.setattr(ra, "EVALS_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--llm", "dev", "--tag", "errtest", "--yes"])

    ra.main()
    saved = list(tmp_path.glob("answer-dev*-errtest.json"))
    assert len(saved) == 1
    data = json.loads(saved[0].read_text(encoding="utf-8"))
    assert data["summary"]["n_generation_errors"] == 2
    assert data["scores"]["dev-a1"]["generation_error"] is True
    assert data["scores"]["dev-u1"]["generation_error"] is True
    assert data["rows"]["dev-a1"]["error"] == "HTTP 500"

    # 同步确认 version_answer.main 遇生成报错也正常落盘且退出码为 0
    v_cases = [{"id": "vp-03", "family": "covid-rentree", "as_of": "2026-12-11", "question": "Mask?",
                "status": {"cl-109": "expired"}, "applicable": []}]
    v_rows = {"vp-03": {"question": "Mask?", "family": "covid-rentree", "as_of": "2026-12-11",
                        "answer": "", "found": False, "warnings": [], "error": "HTTP 500", "sources": [],
                        "retrieved": [], "first_hits_meta": [], "first_hits_sha256": "abc",
                        "rewrite_digest": {"source": "llm", "queries_sha256": "rw1"}, "verify": {},
                        "llm_calls": 1, "usage_rewrite": [], "usage_answer": [], "latency": {"retrieve": 0.1, "generate": 0.2}}}
    v_grades = {"vp-03": grade_version_case(v_cases[0], v_rows["vp-03"])}
    v_summary = va.summarize_version_answers(v_cases, v_rows, v_grades)
    monkeypatch.setattr(va, "load_cases", lambda priv: v_cases)
    monkeypatch.setattr(va, "results_dir", lambda priv: tmp_path)
    monkeypatch.setattr(va, "load_cache", lambda priv: {})
    monkeypatch.setattr(va, "run_version_answers", lambda *a, **kw: (v_rows, v_grades, v_summary))
    monkeypatch.setattr(va, "use_cache", lambda folder, roles: nullcontext(None))
    monkeypatch.setattr(va.runopts, "confirm_budget", lambda total, args: None)
    monkeypatch.setattr(va, "EVALS_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["version_answer", "--llm", "dev", "--engine", "legacy", "--tag", "verr", "--yes"])

    assert va.main() == 0
    vsaved = list(tmp_path.glob("version-answer-legacy*-verr.json"))
    assert len(vsaved) == 1
    vdata = json.loads(vsaved[0].read_text(encoding="utf-8"))
    assert vdata["summary"]["generation_error_count"] == 1
    assert vdata["grades"]["vp-03"]["outcome"] == "generation_error"


def test_version_suite_integrity_catches_as_of_rewrite_hits_rows_grades_and_expected_mismatch():
    """Codex P0-2 复现回归：版本专项同题号但 as_of / rewrite_digest / first_hits_sha256 不一致必须拦截。"""
    llm_cfg = {"rewrite": {"provider": "deepseek", "model": "m"}, "answer": {"provider": "deepseek", "model": "m"}}
    b0_ver_bad = {
        "summary": {"engine": "legacy", "version_rules": False, "llm": llm_cfg, "applicable_cited_count": 0},
        "grades": {
            "vd-01": {"as_of": "2026-03-01", "outcome": "wrong_version", "cited_applicable": [], "cited_wrong": ["a"], "used_lookup_versions": False, "needs_clarification": False},
            "vd-02": {"as_of": "2026-12-11", "outcome": "wrong_version", "cited_applicable": [], "cited_wrong": ["b"], "used_lookup_versions": False, "needs_clarification": False},
        },
        "rows": {
            "vd-01": {"as_of": "2026-03-01", "rewrite_digest": {"queries_sha256": "rw_a"}, "first_hits_sha256": "hits_a", "llm_calls": 2},
            "vd-02": {"as_of": "2026-12-11", "rewrite_digest": {"queries_sha256": "rw_b"}, "first_hits_sha256": "hits_b", "llm_calls": 2},
        },
    }
    g2_ver_bad = {
        "summary": {"engine": "agent", "version_rules": False, "llm": llm_cfg, "applicable_cited_count": 2},
        "grades": {
            "vd-01": {"as_of": "2026-09-01", "outcome": "correct_version", "cited_applicable": ["a1"], "cited_wrong": [], "used_lookup_versions": True, "needs_clarification": False},
            "vd-02": {"as_of": "2026-12-11", "outcome": "correct_version", "cited_applicable": ["b1"], "cited_wrong": [], "used_lookup_versions": True, "needs_clarification": False},
        },
        "rows": {
            "vd-01": {"as_of": "2026-09-01", "rewrite_digest": {"queries_sha256": "rw_DIFF"}, "first_hits_sha256": "hits_DIFF", "llm_calls": 3},
            "vd-02": {"as_of": "2026-12-11", "rewrite_digest": {"queries_sha256": "rw_b"}, "first_hits_sha256": "hits_b", "llm_calls": 3},
        },
    }

    ok, issues = _check_version_suite_integrity(
        b0_ver_bad, g2_ver_bad, expected_ids={"vd-01", "vd-02", "vd-03"}, main_version_rules=False,
    )
    assert ok is False
    assert any(i.startswith("version_suite_expected_cases_mismatch") for i in issues)
    assert any(i.startswith("version_suite_as_of_mismatch") for i in issues)
    assert any(i.startswith("version_suite_rewrite_mismatch") for i in issues)
    assert any(i.startswith("version_suite_first_hits_mismatch") for i in issues)

    # 校验 rows/grades 题号不一致与缺失 engine
    bad_rg = dict(b0_ver_bad, summary={"version_rules": False, "llm": llm_cfg}, rows={"vd-01": b0_ver_bad["rows"]["vd-01"]})
    ok2, issues2 = _check_version_suite_integrity(bad_rg, g2_ver_bad)
    assert ok2 is False
    assert "version_suite_b0_rows_grades_mismatch" in issues2
    assert any(i.startswith("version_suite_b0_engine") for i in issues2)

    # 完全一致时必须通过
    g2_ver_ok = {
        "summary": {"engine": "agent", "version_rules": False, "llm": llm_cfg, "applicable_cited_count": 2},
        "grades": {
            "vd-01": {"as_of": "2026-03-01", "outcome": "correct_version", "cited_applicable": ["a1"], "cited_wrong": [], "used_lookup_versions": True, "needs_clarification": False},
            "vd-02": {"as_of": "2026-12-11", "outcome": "correct_version", "cited_applicable": ["b1"], "cited_wrong": [], "used_lookup_versions": True, "needs_clarification": False},
        },
        "rows": {
            "vd-01": {"as_of": "2026-03-01", "rewrite_digest": {"queries_sha256": "rw_a"}, "first_hits_sha256": "hits_a", "llm_calls": 3},
            "vd-02": {"as_of": "2026-12-11", "rewrite_digest": {"queries_sha256": "rw_b"}, "first_hits_sha256": "hits_b", "llm_calls": 3},
        },
    }
    ok3, issues3 = _check_version_suite_integrity(
        b0_ver_bad, g2_ver_ok, expected_ids={"vd-01", "vd-02"}, main_version_rules=False,
    )
    assert ok3 is True and issues3 == []

