"""T05 S4 工具自主选择图 G2 单元测试（不调用真实付费模型）。

覆盖范围：
1. docs/agent-workflow.md 第 11 节三个公开例子（普通问答、跨学年版本查询、资料不足 stop）。
2. Opus 审查提出的 7 项集成要求：
   - read_section 扩读后原位替换旧出处并去掉已覆盖同节旧块；
   - 版本说明 note 单独传给生成模型，不作为可引用 [n] 出处；
   - 新增资料判断涵盖新出处、新版本说明与 needs_clarification；
   - 同轮多个 search_more 合并为一次调用；
   - need 缺失或不合法时按原 retrieve_more 和动态名额兜底，合法 stop 不被兜底覆盖；
   - 跨轮 used 集合去重与失败工具的重试策略；
   - VERSION_RULES 开关严格控制 lookup_versions 自动兜底。
3. G2 专属预算（2 轮、每轮 2 工具、上下文 10 条、每题总模型调用 <= 5 含改写和格式重试、8 秒仅拦第 2 轮），
   并确认预算不限制 G1 / legacy。
4. 降级保留 best、answer_question(engine="agent") 路由、改写调用记账、公开隔离与 LangSmith 强关。
"""
from __future__ import annotations

import json
import os
import time
from contextlib import nullcontext
from dataclasses import replace
from datetime import date
from typing import Any

import httpx
import pytest

import app.agent.graph as graph_mod
import app.agent.run as run_mod
import app.answer as answer_mod
import app.llm as llm_mod
import app.retrieval.pipeline as pipeline_mod
import app.retrieval.rewrite as rewrite_mod
import evals.run_answer as eval_answer_mod
from app.agent.graph import answer_agent, answer_graph
from app.agent.run import AskOptions, answer_question, rewrite_budget_calls
from app.agent.tools import ToolCtx, ToolResult
from app.ingest.chunker import Chunk
from app.ingest.models import Section
from app.ingest.store import write_document
from app.llm import LLMFormatError
from app.retrieval.hits import Hit, fetch_hits
from app.retrieval.pipeline import Result
from app.retrieval.rewrite import Rewrite
from tests.test_versioning import TODAY, _hit as _db_hit, fam_db  # noqa: F401
from tests.test_versions import _doc, test_db  # noqa: F401


def _hit(
    doc_id: str,
    text: str,
    *,
    section_id: str | None = None,
    chunk_id: str | None = None,
    chunk_ids: list[str] | None = None,
    lang: str = "en",
    validity: str = "current",
    access: str = "public",
    version_code: str = "",
    version_note: str = "",
) -> Hit:
    sid = section_id or f"{doc_id}#h1"
    cid = chunk_id or f"{sid}#0"
    cids = list(chunk_ids) if chunk_ids is not None else [cid]
    return Hit(
        chunk_id=cid,
        score=0.8,
        text=text,
        lang=lang,
        doc_id=doc_id,
        title=f"Doc {doc_id}",
        path=["Root", "Sec"],
        page=1,
        version=None,
        effective_from=None,
        validity=validity,
        access=access,
        source_url=f"https://example.test/{doc_id}",
        section_id=sid,
        chunk_ids=cids,
        version_code=version_code,
        version_note=version_note,
    )


def _ctx(
    question: str,
    hits: list[Hit],
    *,
    rewrite: Rewrite | None = None,
    versions: bool = False,
    include_private: bool = False,
    as_of: date | None = date(2026, 12, 11),
) -> ToolCtx:
    return ToolCtx(
        conn=None,  # type: ignore[arg-type]
        index=None,  # type: ignore[arg-type]
        get_embedder=lambda: None,  # type: ignore[return-value]
        model="bge-m3",
        question=question,
        rewrite=rewrite or Rewrite(question),
        context=list(hits),
        include_private=include_private,
        has_vectors=True,
        versions=versions,
        as_of=as_of,
    )


def _patch_llm(monkeypatch: pytest.MonkeyPatch, script: list[Any]):
    """按脚本顺序响应 chat_json，记录每次请求的 prompt / system / private。"""
    calls: list[dict[str, Any]] = []
    it = iter(script)

    def fake_chat_json(prompt, *, role="answer", system="", max_tokens=1500, temperature=0.0,
                       private=False, check=None):
        calls.append({"prompt": prompt, "system": system, "private": private, "temperature": temperature,
                      "max_tokens": max_tokens})
        item = next(it)
        if isinstance(item, Exception):
            raise item
        if check is not None:
            err = check(item)
            if err:
                raise LLMFormatError(err)
        return item

    monkeypatch.setattr(answer_mod, "has_key", lambda role="answer": True)
    monkeypatch.setattr(answer_mod, "chat_json", fake_chat_json)
    # graph 模块在导入时直接绑定了 has_key；测试里模拟“有可用生成模型”时必须同时替换，
    # 否则无真实密钥的公开副本会把已模拟的生成调用计为 0 次（依赖 .env 密钥的假象）。
    monkeypatch.setattr(graph_mod, "has_key", lambda role="answer": True)
    return calls


# ---------- 1. 设计稿第 11 节：三个公开例子 ----------

def test_g2_ex1_normal_qa_full_no_tools(monkeypatch):
    """例 1（dev-021）：首轮即 full，不调任何工具，不增加模型调用。"""
    hits = [
        _hit("cl-010", "Non-EU students must validate their VLS-TS visa within 3 months and register on Ameli."),
    ]
    calls = _patch_llm(monkeypatch, [
        {
            "sufficiency": "full",
            "missing": [],
            "missing_core": False,
            "missing_queries": [],
            "need": [],
            "found": True,
            "answer": "抵法后需在 3 个月内完成 VLS-TS 签证验证，并注册法国医保 Ameli [1]。",
        },
    ])
    tool_invoked = []
    monkeypatch.setattr(graph_mod, "search_more", lambda *a, **kw: tool_invoked.append("search_more"))
    monkeypatch.setattr(graph_mod, "read_section", lambda *a, **kw: tool_invoked.append("read_section"))
    monkeypatch.setattr(graph_mod, "versions_for", lambda *a, **kw: tool_invoked.append("versions_for"))

    q = "我是非欧盟学生，拿着学生签证到了法国，要先办哪两件手续？"
    ans = answer_agent(q, hits, _ctx(q, hits), initial_llm_calls=1)

    assert ans.found is True
    assert ans.sufficiency == "full"
    assert len(calls) == 1
    assert tool_invoked == []
    assert ans.verify["engine"] == "agent"
    assert ans.verify["rounds"] == 0
    assert ans.verify["llm_calls"] == 2  # 改写 1 + 生成 1
    assert ans.verify["stop_reason"] == "full"
    assert ans.verify["tool_calls"] == []
    assert "need 字段" in calls[0]["system"]


def test_g2_ex2_cross_year_lookup_versions_and_version_rules_switch(monkeypatch):
    """例 2（vd-03）：跨学年版本查询，以及 VERSION_RULES 开关对自动兜底的控制（Opus 要求 2、7）。"""
    q = "In the 2025-26 academic year, how many research laboratories did Centrale Lille have?"
    h_curr = _hit("cl-002", "In 2026-27, Centrale Lille has 7 research laboratories.", version_code="other_year",
                  version_note="｜不是问题问的学年（2026-27）")
    h_2526 = _hit("cl-152", "In 2025-26, Centrale Lille had 6 research laboratories.", version_code="applicable",
                  version_note="｜适用于 2025-26 学年")
    ver_note = "【同族版本核查】文档族：Fact Sheet（适用版本：cl-152）"

    # (a) VERSION_RULES=False，模型主动请求 lookup_versions
    calls = _patch_llm(monkeypatch, [
        {
            "sufficiency": "partial",
            "missing": ["2025-26 academic year laboratory count"],
            "missing_core": True,
            "missing_queries": ["Fact Sheet 2025-26 laboratories"],
            "need": [{"tool": "lookup_versions", "source": 1, "academic_year": "2025-26"}],
            "found": True,
            "answer": "In 2026-27 there are 7 laboratories [1], but 2025-26 data is missing.",
        },
        {
            "sufficiency": "full",
            "missing": [],
            "missing_core": False,
            "missing_queries": [],
            "need": [],
            "found": True,
            "answer": "In the 2025-26 academic year, Centrale Lille had 6 research laboratories [2] (compared to 7 in the 2026-27 academic year [1]).",
        },
    ])
    ver_calls: list[tuple[str, str | None]] = []

    def fake_versions(ctx, hit, ay):
        ver_calls.append((hit.doc_id, ay))
        return ToolResult(hits=[h_2526], note=ver_note, status="ok", info={"ms": 3})

    monkeypatch.setattr(graph_mod, "versions_for", fake_versions)

    ans = answer_agent(q, [h_curr], _ctx(q, [h_curr], versions=False), initial_llm_calls=1)
    assert ver_calls == [("cl-002", "2025-26")]
    assert ans.found is True
    assert ans.sufficiency == "full"
    assert ans.verify["rounds"] == 1
    assert ans.verify["llm_calls"] == 3  # 改写 1 + 生成 2
    assert ans.verify["stop_reason"] == "full"
    assert any(s["doc_id"] == "cl-152" for s in ans.sources)
    # 版本 note 单独传入 prompt，不编号、不进 sources
    assert "【补充说明" in calls[1]["prompt"]
    assert ver_note in calls[1]["prompt"]
    assert "[3]" not in calls[1]["prompt"]
    assert all(ver_note not in s["text"] for s in ans.sources)

    # (b) VERSION_RULES=False，模型没提 lookup_versions 时，绝不自动兜底查版本
    ver_calls.clear()
    _patch_llm(monkeypatch, [
        {
            "sufficiency": "partial",
            "missing": ["2025-26 count"],
            "missing_core": True,
            "missing_queries": [],
            "need": [],
            "found": True,
            "answer": "Only the 2026-27 academic year edition shows 7 laboratories [1].",
        },
    ])
    ans_no_auto = answer_agent(q, [h_curr], _ctx(q, [h_curr], versions=False), more=None)
    assert ver_calls == []
    assert ans_no_auto.verify["rounds"] == 0

    # (c) VERSION_RULES=True，模型没提 lookup_versions 时，代码自动补一次 lookup_versions
    ver_calls.clear()
    _patch_llm(monkeypatch, [
        {
            "sufficiency": "partial",
            "missing": ["2025-26 count"],
            "missing_core": True,
            "missing_queries": [],
            "need": [],
            "found": True,
            "answer": "Only the 2026-27 academic year edition shows 7 laboratories [1].",
        },
        {
            "sufficiency": "full",
            "missing": [],
            "missing_core": False,
            "missing_queries": [],
            "need": [],
            "found": True,
            "answer": "In 2025-26 there were 6 laboratories [2].",
        },
    ])
    ans_auto = answer_agent(q, [h_curr], _ctx(q, [h_curr], versions=True), more=None)
    assert ver_calls == [("cl-002", "2025-26")]
    assert ans_auto.verify["rounds"] == 1
    assert ans_auto.verify["stop_reason"] == "full"
    assert any(t.get("auto_version") is True for t in ans_auto.verify["trace"] if t.get("node") == "route")


def test_g2_ex3_insufficient_stop_tool_blocks_fallback_and_auto_version(monkeypatch):
    """例 3（dev-053）：模型明确给 stop，直接停止，不走 retrieve_more 也不走自动版本兜底。"""
    q = "For the 2025-26 academic year, how much is the CVEC, and can I get it refunded if I leave partway through?"
    hits = [_hit("cl-040", "The CVEC fee for 2025-26 is 105 euros. Contact Scolarite for fee questions.",
                 version_code="other_year")]
    _patch_llm(monkeypatch, [
        {
            "sufficiency": "partial",
            "missing": ["Whether CVEC can be refunded if leaving partway through"],
            "missing_core": True,
            "missing_queries": ["CVEC refund leave partway"],
            "need": [{"tool": "stop", "reason": "not_in_documents"}],
            "found": True,
            "answer": "For the 2025-26 academic year, the CVEC is 105 euros [1]. The documents do not mention mid-year refunds; please contact Scolarite [1].",
        },
    ])
    called = []
    monkeypatch.setattr(graph_mod, "versions_for", lambda *a, **kw: called.append("versions_for"))

    def fail_more(qs, limit):
        called.append("more")
        return []

    # 即使 VERSION_RULES=True 且提供了 more，合法 stop 也不被兜底覆盖
    ans = answer_agent(q, hits, _ctx(q, hits, versions=True), more=fail_more, initial_llm_calls=1)
    assert called == []
    assert ans.found is True
    assert ans.verify["rounds"] == 0
    assert ans.verify["llm_calls"] == 2
    assert ans.verify["stop_reason"] == "stop_tool"


# ---------- 2. Opus 审查 7 项集成要求专项测试 ----------

def test_g2_req1_read_section_replaces_in_place_and_drops_covered_same_section_chunks(monkeypatch):
    """要求 1：read_section 扩读后通过 call.hit 原位替换旧出处，并移除同节旧片段。"""
    h1_part = _hit("cl-020", "Housing deposit is 500 euros.", section_id="cl-020#h2", chunk_id="cl-020#h2#0")
    h2_other = _hit("cl-030", "Campus library opens at 8:00.", section_id="cl-030#h1", chunk_id="cl-030#h1#0")
    h3_same_sec = _hit("cl-020", "Short tail note.", section_id="cl-020#h2", chunk_id="cl-020#h2#2")
    h1_full = _hit(
        "cl-020",
        "Housing deposit is 500 euros. Exception: CROUS scholarship holders pay 250 euros. Short tail note.",
        section_id="cl-020#h2",
        chunk_id="cl-020#h2#0",
        chunk_ids=["cl-020#h2#0", "cl-020#h2#1", "cl-020#h2#2"],
    )

    calls = _patch_llm(monkeypatch, [
        {
            "sufficiency": "partial",
            "missing": ["Scholarship holder exception"],
            "missing_core": True,
            "missing_queries": [],
            "need": [{"tool": "read_section", "source": 1}],
            "found": True,
            "answer": "Housing deposit is 500 euros [1], exceptions are not shown.",
        },
        {
            "sufficiency": "full",
            "missing": [],
            "missing_core": False,
            "missing_queries": [],
            "need": [],
            "found": True,
            "answer": "Housing deposit is 500 euros, reduced to 250 euros for CROUS scholarship holders [1].",
        },
    ])

    def fake_read_section(ctx, hit):
        assert hit is h1_part
        return ToolResult(hits=[h1_full], status="ok", info={"added_chunks": 2, "ms": 2})

    monkeypatch.setattr(graph_mod, "read_section", fake_read_section)

    ans = answer_agent("What is the housing deposit and any exception?",
                       [h1_part, h2_other, h3_same_sec],
                       _ctx("What is the housing deposit?", [h1_part, h2_other, h3_same_sec]))

    assert ans.sufficiency == "full"
    assert ans.verify["rounds"] == 1
    # 第二轮 prompt 中 [1] 是扩读后的完整正文，同节旧块 h3_same_sec 已被去重，只剩 2 条出处
    p2 = calls[1]["prompt"]
    assert "Exception: CROUS scholarship holders pay 250 euros." in p2
    assert "[1] 出处：" in p2 and "[2] 出处：" in p2 and "[3] 出处：" not in p2
    assert len(ans.context) == 2
    assert ans.context[0]["text"] == h1_full.text


def test_g2_req2_invalid_citation_to_version_note_is_stripped(monkeypatch):
    """要求 2：模型若错误给版本说明编了 [N+1] 引用编号，会被 renumber 剥离并告警。"""
    h1 = _hit("cl-002", "In 2026-27 there are 7 labs.")
    calls = _patch_llm(monkeypatch, [
        {
            "sufficiency": "partial",
            "missing": ["version status"],
            "missing_core": True,
            "missing_queries": [],
            "need": [{"tool": "lookup_versions", "source": 1}],
            "found": True,
            "answer": "There are 7 labs [1].",
        },
        {
            "sufficiency": "full",
            "missing": [],
            "missing_core": False,
            "missing_queries": [],
            "need": [],
            "found": True,
            "answer": "There are 7 labs [1], confirmed by the version table [2].",
        },
    ])
    monkeypatch.setattr(
        graph_mod, "versions_for",
        lambda ctx, hit, ay: ToolResult(hits=[], note="【同族版本核查】仅一版 cl-002", status="ok", info={"ms": 1}),
    )

    ans = answer_agent("How many labs?", [h1], _ctx("How many labs?", [h1]))
    assert "[2]" not in ans.text
    assert len(ans.sources) == 1
    assert any("去掉了不存在的引用编号：[2]" in w for w in ans.warnings)
    assert "【同族版本核查】仅一版 cl-002" in calls[1]["prompt"]


def test_g2_req3_continuation_on_note_only_and_clarification_only_and_no_new(monkeypatch):
    """要求 3：判断新增资料覆盖新出处、新版本说明、以及首次触发 needs_clarification；三者皆无才停。"""
    h1 = _hit("cl-050", "Dual curriculum rules apply to cohort A.")

    # Case A：仅有新 note（hits=[]）也进入下一轮
    _patch_llm(monkeypatch, [
        {
            "sufficiency": "partial", "missing": ["cohort"], "missing_core": True, "missing_queries": [],
            "need": [{"tool": "lookup_versions", "source": 1}],
            "found": True, "answer": "Cohort A rules [1].",
        },
        {
            "sufficiency": "full", "missing": [], "missing_core": False, "missing_queries": [], "need": [],
            "found": True, "answer": "Cohort A rules apply [1].",
        },
    ])
    monkeypatch.setattr(
        graph_mod, "versions_for",
        lambda ctx, hit, ay: ToolResult(hits=[], note="【同族版本核查】cl-050 为最新", status="ok", info={"ms": 1}),
    )
    a_note = answer_agent("Which curriculum applies?", [h1], _ctx("Which curriculum applies?", [h1]))
    assert a_note.verify["rounds"] == 1
    assert a_note.verify["stop_reason"] == "full"
    assert len(a_note.verify["version_notes"]) == 1

    # Case B：仅有 needs_clarification=True（hits=[]，note=""）也进入下一轮并记录标记
    _patch_llm(monkeypatch, [
        {
            "sufficiency": "partial", "missing": ["cohort"], "missing_core": True, "missing_queries": [],
            "need": [{"tool": "lookup_versions", "source": 1}],
            "found": True, "answer": "Cohort A rules [1].",
        },
        {
            "sufficiency": "full", "missing": [], "missing_core": False, "missing_queries": [], "need": [],
            "found": True, "answer": "Cohort A rules apply; please confirm your cohort [1].",
        },
    ])
    monkeypatch.setattr(
        graph_mod, "versions_for",
        lambda ctx, hit, ay: ToolResult(hits=[], note="", status="ok", needs_clarification=True, info={"ms": 1}),
    )
    a_clar = answer_agent("Which curriculum applies?", [h1], _ctx("Which curriculum applies?", [h1]))
    assert a_clar.verify["rounds"] == 1
    assert a_clar.verify["needs_clarification"] is True

    # Case C：hits=[]、note=""、needs_clarification=False → stop_reason="no_new"
    _patch_llm(monkeypatch, [
        {
            "sufficiency": "partial", "missing": ["cohort"], "missing_core": True, "missing_queries": [],
            "need": [{"tool": "lookup_versions", "source": 1}],
            "found": True, "answer": "Cohort A rules [1].",
        },
    ])
    monkeypatch.setattr(
        graph_mod, "versions_for",
        lambda ctx, hit, ay: ToolResult(hits=[], note="", status="no_new", needs_clarification=False, info={"ms": 1}),
    )
    a_nonew = answer_agent("Which curriculum applies?", [h1], _ctx("Which curriculum applies?", [h1]))
    assert a_nonew.verify["rounds"] == 0
    assert a_nonew.verify["stop_reason"] == "no_new"


def test_g2_req4_merges_multiple_search_more_in_same_round(monkeypatch):
    """要求 4：同一轮模型给出 2 个 search_more，合并为一次 search_more(ctx, [q1, q2], limit=...) 调用。"""
    hits = [_hit("cl-001", "General registration info."), _hit("cl-002", "Campus map info.")]
    new_hit = _hit("cl-099", "Scholarship deadline is October 15.")
    _patch_llm(monkeypatch, [
        {
            "sufficiency": "partial",
            "missing": ["scholarship deadline", "emergency fund"],
            "missing_core": True,
            "missing_queries": [],
            "need": [
                {"tool": "search_more", "query": "bourse CROUS deadline"},
                {"tool": "search_more", "query": "aide sociale urgence"},
            ],
            "found": True,
            "answer": "Registration info is available [1], scholarship deadline is missing.",
        },
        {
            "sufficiency": "full",
            "missing": [],
            "missing_core": False,
            "missing_queries": [],
            "need": [],
            "found": True,
            "answer": "Scholarship deadline is October 15 [2].",
        },
    ])
    sm_calls: list[tuple[list[str], int]] = []

    def fake_search_more(ctx, queries, limit=4):
        sm_calls.append((list(queries), limit))
        return ToolResult(hits=[new_hit], status="ok", info={"from_base": 0, "from_query": 1, "ms": 5})

    monkeypatch.setattr(graph_mod, "search_more", fake_search_more)

    ans = answer_agent("Scholarship deadline?", hits, _ctx("Scholarship deadline?", hits))
    assert len(sm_calls) == 1
    assert sm_calls[0] == (["bourse CROUS deadline", "aide sociale urgence"], 9)  # 10 - 1 cited
    assert ans.verify["rounds"] == 1
    assert ans.verify["stop_reason"] == "full"


def test_g2_req5_missing_or_invalid_need_falls_back_to_legacy_more_with_dynamic_quota(monkeypatch):
    """要求 5：need 缺失或不合法时，首轮符合补查条件的沿用原 retrieve_more 逻辑和动态名额。"""
    h1 = _hit("cl-001", "Tuition fee is 2770 euros.")
    h2 = _hit("cl-002", "Installment payment is allowed.")
    h_new = _hit("cl-003", "Fee waiver applies to Eiffel fellows.")

    # (a) need 缺失，partial 引用了 2 条 → 动态名额 10 - 2 = 8
    _patch_llm(monkeypatch, [
        {
            "sufficiency": "partial",
            "missing": ["waiver conditions"],
            "missing_core": True,
            "missing_queries": ["exoneration frais inscription"],
            "need": [],
            "found": True,
            "answer": "Tuition is 2770 euros [1] and installments are allowed [2].",
        },
        {
            "sufficiency": "full",
            "missing": [],
            "missing_core": False,
            "missing_queries": [],
            "need": [],
            "found": True,
            "answer": "Tuition is 2770 euros [1], installments allowed [2], Eiffel fellows are waived [3].",
        },
    ])
    more_log: list[tuple[list[str], int]] = []

    def fake_more(qs, limit):
        more_log.append((list(qs), limit))
        return [h_new]

    ans = answer_agent("Tuition fee and waivers?", [h1, h2], _ctx("Tuition fee?", [h1, h2]), more=fake_more)
    assert more_log == [(["exoneration frais inscription"], 8)]
    assert ans.verify["rounds"] == 1
    assert ans.verify["tool_calls"][0]["args"]["fallback"] is True

    # (b) need 非法（非列表 / 未知工具 / 越界 source），none → 动态名额 10 - 0 = 10
    more_log.clear()
    _patch_llm(monkeypatch, [
        {
            "sufficiency": "none",
            "missing": ["waiver conditions"],
            "missing_core": True,
            "missing_queries": ["exoneration boursier"],
            "need": [{"tool": "bad_tool"}, {"tool": "read_section", "source": 99}],
            "found": False,
            "answer": "Not found.",
        },
        {
            "sufficiency": "full",
            "missing": [],
            "missing_core": False,
            "missing_queries": [],
            "need": [],
            "found": True,
            "answer": "Fee waiver applies to Eiffel fellows [1].",
        },
    ])
    ans2 = answer_agent("Waivers?", [h1, h2], _ctx("Waivers?", [h1, h2]), more=fake_more)
    assert more_log == [(["exoneration boursier"], 10)]
    assert ans2.found is True
    assert ans2.verify["rounds"] == 1


def test_g2_req6_used_set_repeat_detection_and_failed_tool_retry_policy(monkeypatch):
    """要求 6：seed_used 拦首轮原词、跨轮拦重复请求、失败工具不锁死且全失败时 stop_reason=error。"""
    h1 = _hit("cl-010", "Base clause.", section_id="cl-010#h1")
    h1_exp = _hit("cl-010", "Base clause with full details.", section_id="cl-010#h1",
                  chunk_ids=["cl-010#h1#0", "cl-010#h1#1"])
    h2 = _hit("cl-011", "Retried search evidence.")

    # (a) 请求与首轮 rewrite 相同的词 → duplicate → stop_reason="repeat"
    rw = Rewrite("wifi password", ["wifi password", "eduroam login"], "llm")
    _patch_llm(monkeypatch, [
        {
            "sufficiency": "none", "missing": ["wifi"], "missing_core": True, "missing_queries": [],
            "need": [{"tool": "search_more", "query": "  EDUROAM   Login "}],
            "found": False, "answer": "Not found.",
        },
    ])
    ans_rep = answer_agent("wifi password", [h1], _ctx("wifi password", [h1], rewrite=rw))
    assert ans_rep.verify["stop_reason"] == "repeat"
    assert ans_rep.verify["rounds"] == 0

    # (b) 第 1 轮两工具一失败（search_more error）一成功（read_section ok）：
    #     失败的 search_more 不锁 used / used_tool_types，第 2 轮允许重试同一检索词并成功；
    #     而第 1 轮已成功的 read_section 在第 2 轮被禁。
    _patch_llm(monkeypatch, [
        {
            "sufficiency": "partial", "missing": ["detail", "extra"], "missing_core": True, "missing_queries": [],
            "need": [
                {"tool": "search_more", "query": "extra rule"},
                {"tool": "read_section", "source": 1},
            ],
            "found": True, "answer": "Base clause [1].",
        },
        {
            "sufficiency": "partial", "missing": ["extra"], "missing_core": True, "missing_queries": [],
            "need": [
                {"tool": "read_section", "source": 1},        # 已被第 1 轮用过，应被拦
                {"tool": "search_more", "query": "extra rule"},  # 上轮失败，本轮允许重试
            ],
            "found": True, "answer": "Base clause with full details [1].",
        },
        {
            "sufficiency": "full", "found": True,
            "answer": "Base clause with full details [1] and retried search evidence [2].",
        },
    ])
    sm_attempts = {"n": 0}

    def flaky_search(ctx, queries, limit=4):
        sm_attempts["n"] += 1
        if sm_attempts["n"] == 1:
            return ToolResult(status="error", error="OperationalError", info={"ms": 2, "error": "OperationalError"})
        return ToolResult(hits=[h2], status="ok", info={"from_base": 0, "from_query": 1, "ms": 2})

    monkeypatch.setattr(graph_mod, "search_more", flaky_search)
    monkeypatch.setattr(graph_mod, "read_section",
                        lambda ctx, hit: ToolResult(hits=[h1_exp], status="ok", info={"added_chunks": 1, "ms": 1}))

    ans_retry = answer_agent("Full rules?", [h1], _ctx("Full rules?", [h1]))
    assert sm_attempts["n"] == 2
    assert ans_retry.verify["rounds"] == 2
    assert ans_retry.verify["stop_reason"] == "full"
    assert ans_retry.found is True

    # (c) 本轮所有工具都报错 → 直接停在 error，不死循环
    _patch_llm(monkeypatch, [
        {
            "sufficiency": "partial", "missing": ["x"], "missing_core": True, "missing_queries": [],
            "need": [{"tool": "search_more", "query": "broken query"}],
            "found": True, "answer": "Partial answer [1].",
        },
    ])
    monkeypatch.setattr(
        graph_mod, "search_more",
        lambda ctx, queries, limit=4: ToolResult(status="error", error="RuntimeError", info={"ms": 1}),
    )
    ans_err = answer_agent("Broken?", [h1], _ctx("Broken?", [h1]))
    assert ans_err.verify["stop_reason"] == "error"
    assert ans_err.found is True  # 保留首轮 partial 回答


# ---------- 3. G2 预算上限（及不限制 G1 / legacy） ----------

def test_g2_budget_max_2_rounds_2_tools_per_round_and_context_cap_10(monkeypatch):
    """验证 2 轮上限、每轮最多 2 工具、上下文截断 <= 10（已引用 → 新资料 → 其余）及终轮短提示。"""
    initial_hits = [_hit(f"cl-{i:03d}", f"Initial clause {i}.") for i in range(1, 9)]  # 8 条
    new_hits = [_hit(f"cl-1{i:02d}", f"New clause {i}.") for i in range(1, 6)]        # 5 条
    h_exp = _hit("cl-001", "Initial clause 1 expanded.", section_id="cl-001#h1",
                 chunk_ids=["cl-001#h1#0", "cl-001#h1#1"])

    calls = _patch_llm(monkeypatch, [
        # 第 1 次生成：提 3 个工具，应只执行前 2 个
        {
            "sufficiency": "partial", "missing": ["m1"], "missing_core": True, "missing_queries": [],
            "need": [
                {"tool": "search_more", "query": "q1"},
                {"tool": "lookup_versions", "source": 1},
                {"tool": "read_section", "source": 2},  # 第 3 个超限丢弃
            ],
            "found": True, "answer": "Clause 8 applies [8].",
        },
        # 第 2 次生成：用第 1 轮没用过的 read_section
        {
            "sufficiency": "partial", "missing": ["m2"], "missing_core": True, "missing_queries": [],
            "need": [{"tool": "read_section", "source": 2}],  # 此时 cl-001 在上下文中，展开后进入第 3 次生成
            "found": True, "answer": "Clause 8 [1] and New 1 [2].",
        },
        # 第 3 次生成（rounds==2）：应切回短提示（不含 need 指导），即使仍 partial 也停在 max_rounds
        {
            "sufficiency": "partial", "found": True,
            "answer": "Clause 8 [1] and expanded info [2].",
        },
    ])
    monkeypatch.setattr(graph_mod, "search_more",
                        lambda ctx, queries, limit=4: ToolResult(hits=new_hits, status="ok", info={"ms": 1}))
    monkeypatch.setattr(graph_mod, "versions_for",
                        lambda ctx, hit, ay: ToolResult(hits=[], note="version note", status="ok", info={"ms": 1}))
    monkeypatch.setattr(graph_mod, "read_section",
                        lambda ctx, hit: ToolResult(hits=[h_exp], status="ok", info={"added_chunks": 1, "ms": 1}))

    ans = answer_agent("Complex question?", initial_hits, _ctx("Complex question?", initial_hits), short_retry=True)
    assert ans.verify["rounds"] == 2
    assert ans.verify["stop_reason"] == "max_rounds"
    assert len(calls) == 3
    # 第 1 轮 route 拒绝了第 3 个工具
    route0 = next(t for t in ans.verify["trace"] if t.get("node") == "route" and t.get("round") == 0)
    assert any(r.get("reason") == "exceeded_round_limit" for r in route0["rejected"])
    # 第 2 次生成上下文截断到 10 条，且第 1 条是首轮引用的 cl-008，紧跟新资料 cl-101..cl-105
    p2 = calls[1]["prompt"]
    assert "[1] 出处：[cl-008" in p2
    assert "[2] 出处：[cl-101" in p2
    assert "[10] 出处：" in p2
    assert "[11] 出处：" not in p2
    assert len(ans.context) <= 10
    # 第 3 次生成（已达 2 轮上限）使用短提示，不再要求 need 字段
    assert "need 字段" not in calls[2]["system"]


def test_g2_budget_max_5_llm_calls_includes_rewrite_format_retry_and_v3(monkeypatch):
    """验证每题总调用上限 5 次（含改写 + 格式重试 + V3 重写），且绝不超支；同时确认 G1 不受此限。"""
    h1 = _hit("cl-001", "The fee is 100 euros.")
    h2 = _hit("cl-002", "Deadline is September 15.")

    # (a) 改写 1 + 生成1(含1次格式重试=2, 累计3) + 生成2(1, 累计4) + V3重写(仅剩1次, 禁格式重试, 格式失败不重试=5)
    calls = _patch_llm(monkeypatch, [
        LLMFormatError("bad json"),  # gen1 第 1 次
        {
            "sufficiency": "partial", "missing": ["deadline"], "missing_core": True, "missing_queries": [],
            "need": [{"tool": "search_more", "query": "deadline"}],
            "found": True, "answer": "The fee is 100 euros [1].",
        },                           # gen1 重试成功 → 累计 3
        {
            "sufficiency": "full", "missing": [], "missing_core": False, "missing_queries": [], "need": [],
            "found": True, "answer": "The fee is 999 euros [1] and deadline is September 15 [2].",  # 999 触发 V2
        },                           # gen2 → 累计 4
        LLMFormatError("bad json in v3"),  # V3 重写时只剩 1 次预算，必须 max_format_retries=0，不再发第 6 次
    ])
    monkeypatch.setattr(graph_mod, "search_more",
                        lambda ctx, queries, limit=4: ToolResult(hits=[h2], status="ok", info={"ms": 1}))

    ans = answer_agent("Fee and deadline?", [h1], _ctx("Fee and deadline?", [h1]), initial_llm_calls=1)
    assert len(calls) == 4  # 加上 initial_llm_calls=1 恰好 5 次，未发第 6 次
    assert ans.verify["llm_calls"] == 5
    assert ans.verify["rewritten"] is False
    assert any("999" in w for w in ans.warnings)

    # (b) 改写 1 + 生成1(含格式重试=2, 累计3) + 生成2(含格式重试=2, 累计5) → V2 报警但预算耗尽，跳过 V3
    calls2 = _patch_llm(monkeypatch, [
        LLMFormatError("bad1"),
        {
            "sufficiency": "partial", "missing": ["deadline"], "missing_core": True, "missing_queries": [],
            "need": [{"tool": "search_more", "query": "deadline"}],
            "found": True, "answer": "The fee is 100 euros [1].",
        },
        LLMFormatError("bad2"),
        {
            "sufficiency": "full", "missing": [], "missing_core": False, "missing_queries": [], "need": [],
            "found": True, "answer": "The fee is 888 euros [1].",  # 触发 V2，但已用满 5 次
        },
    ])
    ans2 = answer_agent("Fee?", [h1], _ctx("Fee?", [h1]), initial_llm_calls=1)
    assert len(calls2) == 4
    assert ans2.verify["llm_calls"] == 5
    assert ans2.verify["stop_reason"] == "budget"
    assert "rewritten" not in ans2.verify
    assert any(t.get("node") == "rewrite" and t.get("skipped") is True for t in ans2.verify["trace"])

    # (c) 入口时预算已为 0（initial_llm_calls=5）也不崩溃
    ans3 = answer_agent("Fee?", [h1], _ctx("Fee?", [h1]), initial_llm_calls=5)
    assert ans3.verify["stop_reason"] == "budget"
    assert ans3.error is not None

    # (d) 反向验证：G1 基线不受 G2 的 5 次预算限制（6 次调用照常完成 V3 重写）
    g1_calls = _patch_llm(monkeypatch, [
        LLMFormatError("g1 bad1"),
        {
            "sufficiency": "partial", "missing": ["deadline"], "missing_core": True, "missing_queries": ["deadline"],
            "found": True, "answer": "The fee is 100 euros [1].",
        },
        LLMFormatError("g1 bad2"),
        {
            "sufficiency": "full", "missing": [], "missing_core": False, "missing_queries": [],
            "found": True, "answer": "The fee is 777 euros [1].",
        },
        LLMFormatError("g1 bad3"),
        {
            "sufficiency": "full", "missing": [], "missing_core": False, "missing_queries": [],
            "found": True, "answer": "The fee is 100 euros [1].",
        },
    ])
    g1_ans = answer_graph("Fee?", [h1], more=lambda qs, limit: [h2])
    assert len(g1_calls) == 6
    assert g1_ans.verify["rewritten"] is True
    assert "100 euros" in g1_ans.text


def test_g2_budget_8s_time_only_blocks_round_2(monkeypatch):
    """验证 8 秒时间预算不拦截第 1 轮，只决定是否进入第 2 轮。"""
    h1 = _hit("cl-001", "Part 1.")
    h2 = _hit("cl-002", "Part 2.")
    now = {"t": 100.0}

    def fake_clock() -> float:
        return now["t"]

    _patch_llm(monkeypatch, [
        {
            "sufficiency": "partial", "missing": ["part2"], "missing_core": True, "missing_queries": [],
            "need": [{"tool": "search_more", "query": "part2"}],
            "found": True, "answer": "Part 1 [1].",
        },
        {
            "sufficiency": "partial", "missing": ["part3"], "missing_core": True, "missing_queries": [],
            "need": [{"tool": "read_section", "source": 1}],
            "found": True, "answer": "Part 1 [1] and Part 2 [2].",
        },
    ])

    def fake_search_more(ctx, queries, limit=4):
        return ToolResult(hits=[h2], status="ok", info={"ms": 1})

    read_called = []
    monkeypatch.setattr(graph_mod, "search_more", fake_search_more)
    monkeypatch.setattr(graph_mod, "read_section", lambda *a, **kw: read_called.append(True))

    # 传 started = 90.0，表示首轮生成结束时已耗时 10s (> 8s)：第 1 轮仍允许执行，第 2 轮被 8s 拦截
    ans = answer_agent(
        "Parts?", [h1], _ctx("Parts?", [h1]),
        started=90.0, time_budget=8.0, clock=fake_clock,
    )
    assert ans.verify["rounds"] == 1
    assert read_called == []
    assert ans.verify["stop_reason"] == "time"


# ---------- 4. 降级保留 best、run.py 路由、公开隔离与 LangSmith ----------

def test_g2_degraded_round2_preserves_best_answer(monkeypatch):
    """补查后回答档位变差（partial -> none），保留第 1 轮最佳回答。"""
    h1 = _hit("cl-001", "Deposit is 300 euros.")
    h2 = _hit("cl-002", "Unrelated parking notice.")
    _patch_llm(monkeypatch, [
        {
            "sufficiency": "partial", "missing": ["refund"], "missing_core": True, "missing_queries": [],
            "need": [{"tool": "search_more", "query": "deposit refund"}],
            "found": True, "answer": "Deposit is 300 euros [1].",
        },
        {
            "sufficiency": "none", "missing": ["all"], "missing_core": True, "missing_queries": [],
            "need": [{"tool": "stop", "reason": "not_in_documents"}],
            "found": False, "answer": "Nothing relevant.",
        },
    ])
    monkeypatch.setattr(graph_mod, "search_more",
                        lambda ctx, queries, limit=4: ToolResult(hits=[h2], status="ok", info={"ms": 1}))

    ans = answer_agent("Deposit?", [h1], _ctx("Deposit?", [h1]))
    assert ans.found is True
    assert "300 euros" in ans.text
    assert ans.verify.get("used_retry") is not True
    assert ans.verify["stop_reason"] == "degraded"


def test_g2_degraded_round2_stops_immediately_even_with_valid_tool_request(monkeypatch):
    """P0 回归（设计稿第 5 节第 7 条）：partial → none 且新草稿仍请求另一合法工具时，
    必须立即停止补查，不执行第 2 轮工具与第 3 次生成，保留首轮最佳回答及引用并正常做 V2 规则检查。"""
    h1 = _hit("cl-001", "Deposit is 300 euros.")
    h2 = _hit("cl-002", "Unrelated parking notice.")
    calls = _patch_llm(monkeypatch, [
        {
            "sufficiency": "partial", "missing": ["refund"], "missing_core": True, "missing_queries": [],
            "need": [{"tool": "search_more", "query": "deposit refund"}],
            "found": True, "answer": "Deposit is 300 euros [1].",
        },
        {
            "sufficiency": "none", "missing": ["all"], "missing_core": True, "missing_queries": [],
            # 即使降级后的新草稿提出第 1 轮未用过的合法工具，也不得进入第 2 轮
            "need": [{"tool": "read_section", "source": 1}],
            "found": False, "answer": "Not found.",
        },
    ])
    monkeypatch.setattr(graph_mod, "search_more",
                        lambda ctx, queries, limit=4: ToolResult(hits=[h2], status="ok", info={"ms": 1}))
    read_called = []
    monkeypatch.setattr(graph_mod, "read_section", lambda *a, **kw: read_called.append(True))

    ans = answer_agent("Deposit and refund?", [h1], _ctx("Deposit and refund?", [h1]))
    assert read_called == []
    assert len(calls) == 2
    assert ans.found is True
    assert "300 euros" in ans.text
    assert [s["doc_id"] for s in ans.sources] == ["cl-001"]
    assert len(ans.context) == 1 and ans.context[0]["doc_id"] == "cl-001"
    assert ans.verify["rounds"] == 1
    assert ans.verify["stop_reason"] == "degraded"
    assert ans.verify.get("used_retry") is not True
    assert "issues_first" in ans.verify and "issues_left" in ans.verify


def test_g2_req1_partial_coverage_preserves_uncovered_cited_same_section_chunk_and_across_rounds(monkeypatch):
    """P0 回归（长章节部分覆盖）：同节含第 1、9 块，引用第 9 块并扩读第 1 块只覆盖 1、2 块时，
    必须保留第 9 块且跨第 2 轮合并也不因同 citation 被误删，同时遵守上下文 10 条上限。"""
    h1 = _hit("cl-020", "Chunk 1 intro.", section_id="cl-020#h2", chunk_id="cl-020#h2:1", chunk_ids=["cl-020#h2:1"])
    h9 = _hit("cl-020", "Chunk 9 late fee is 50 euros.", section_id="cl-020#h2", chunk_id="cl-020#h2:9",
              chunk_ids=["cl-020#h2:9"])
    # 额外塞 8 条其他文档凑满 10 条上下文，验证保留顺序与上限
    others = [_hit(f"cl-2{i:02d}", f"Other doc {i}.") for i in range(1, 9)]
    init_hits = [h1, h9, *others]  # 共 10 条

    h1_exp = _hit(
        "cl-020",
        "Chunk 1 intro. Chunk 2 deposit is 200 euros.",
        section_id="cl-020#h2",
        chunk_id="cl-020#h2:1",
        chunk_ids=["cl-020#h2:1", "cl-020#h2:2"],  # 未覆盖 :9
    )
    h_extra = _hit("cl-099", "Deadline is October 10.")

    calls = _patch_llm(monkeypatch, [
        {
            "sufficiency": "partial", "missing": ["deposit", "deadline"], "missing_core": True, "missing_queries": [],
            "need": [{"tool": "read_section", "source": 1}],
            "found": True, "answer": "Late fee is 50 euros [2].",  # 引用第 9 块
        },
        {
            "sufficiency": "partial", "missing": ["deadline"], "missing_core": True, "missing_queries": [],
            "need": [{"tool": "search_more", "query": "payment deadline"}],
            "found": True, "answer": "Late fee is 50 euros [1] and deposit is 200 euros [2].",
        },
        {
            "sufficiency": "full", "found": True,
            "answer": "Late fee is 50 euros [1], deposit is 200 euros [2], deadline is October 10 [3].",
        },
    ])
    monkeypatch.setattr(graph_mod, "read_section",
                        lambda ctx, hit: ToolResult(hits=[h1_exp], status="ok", info={"added_chunks": 1, "ms": 1}))
    monkeypatch.setattr(graph_mod, "search_more",
                        lambda ctx, queries, limit=4: ToolResult(hits=[h_extra], status="ok", info={"ms": 1}))

    ans = answer_agent("Fees and deadline?", init_hits, _ctx("Fees and deadline?", init_hits))
    assert ans.verify["rounds"] == 2
    assert ans.verify["stop_reason"] == "full"
    # 第 2 轮 prompt 同时保留已引用的第 9 块 [1] 与扩读后的 1-2 块 [2]，且不超过 10 条
    p2 = calls[1]["prompt"]
    assert "[1] 出处：[cl-020" in p2 and "Chunk 9 late fee is 50 euros." in p2
    assert "[2] 出处：[cl-020" in p2 and "Chunk 2 deposit is 200 euros." in p2
    assert "[11] 出处：" not in p2
    # 第 3 轮（经过第 2 轮 search_more 合并后）仍同时保留 h9 与 h1_exp，且上下文 <= 10
    p3 = calls[2]["prompt"]
    assert "Chunk 9 late fee is 50 euros." in p3
    assert "Chunk 2 deposit is 200 euros." in p3
    assert "Deadline is October 10." in p3
    assert len(ans.context) == 10


def test_g2_req1_full_coverage_replaces_cited_chunk_without_duplicates(monkeypatch):
    """P0 回归（完整覆盖）：引用同节第 9 块、扩读第 1 块且扩读完整覆盖 1、2、9 块时，
    原位替换为一条扩读结果，不产生重复出处。"""
    h1 = _hit("cl-020", "Chunk 1.", section_id="cl-020#h2", chunk_id="cl-020#h2:1", chunk_ids=["cl-020#h2:1"])
    h_other = _hit("cl-030", "Library hours.")
    h9 = _hit("cl-020", "Chunk 9 late fee is 50 euros.", section_id="cl-020#h2", chunk_id="cl-020#h2:9",
              chunk_ids=["cl-020#h2:9"])
    h_full = _hit(
        "cl-020",
        "Chunk 1. Chunk 2 deposit is 200 euros. Chunk 9 late fee is 50 euros.",
        section_id="cl-020#h2",
        chunk_id="cl-020#h2:1",
        chunk_ids=["cl-020#h2:1", "cl-020#h2:2", "cl-020#h2:9"],
    )
    calls = _patch_llm(monkeypatch, [
        {
            "sufficiency": "partial", "missing": ["deposit"], "missing_core": True, "missing_queries": [],
            "need": [{"tool": "read_section", "source": 1}],
            "found": True, "answer": "Late fee is 50 euros [3].",
        },
        {
            "sufficiency": "full", "missing": [], "missing_core": False, "missing_queries": [], "need": [],
            "found": True, "answer": "Deposit is 200 euros and late fee is 50 euros [1].",
        },
    ])
    monkeypatch.setattr(graph_mod, "read_section",
                        lambda ctx, hit: ToolResult(hits=[h_full], status="ok", info={"added_chunks": 2, "ms": 1}))

    ans = answer_agent("Deposit and late fee?", [h1, h_other, h9], _ctx("Deposit?", [h1, h_other, h9]))
    assert ans.verify["stop_reason"] == "full"
    assert len(ans.context) == 2
    assert ans.context[0]["text"] == h_full.text
    assert ans.context[1]["doc_id"] == "cl-030"
    assert "[3] 出处：" not in calls[1]["prompt"]


# ---------- 4b. P0 回归：统一评测入口与 /ask 的调用预算和时间预算 ----------

def _setup_fake_eval_env(monkeypatch: pytest.MonkeyPatch, hits: list[Hit], cache_data: dict[str, dict]):
    """搭建断网的 evals.run_answer.run_generation 运行环境（不连 DB、不加载 BGE-M3、不写盘）。"""
    class _FakeEmb:
        def encode(self, xs):
            return [[0.0]] * len(xs)

    monkeypatch.setattr(eval_answer_mod, "connect", lambda: nullcontext(object()))
    monkeypatch.setattr(eval_answer_mod, "build_index", lambda conn, priv: object())
    monkeypatch.setattr(eval_answer_mod, "get_embedder", lambda m: _FakeEmb())
    monkeypatch.setattr(eval_answer_mod, "load_cache", lambda priv: dict(cache_data))
    monkeypatch.setattr(eval_answer_mod, "save_cache", lambda cache, priv: None)
    monkeypatch.setattr(
        run_mod,
        "retrieve",
        lambda conn, idx, emb, model, q, k, mode, use_rw, priv, has_vec, rw=None, **kw:
            Result(list(hits), mode, rw if rw is not None else (rewrite_mod.rewrite(q) if use_rw else Rewrite(q))),
    )
    monkeypatch.setattr(llm_mod, "role_config", lambda role: llm_mod.RoleConfig(
        role=role, provider="qwen", base_url="https://maas.qianwenaiapi.com/v1",
        model="qwen3.7-flash", api_key="test-key", thinking="off", timeout=10.0,
    ))
    monkeypatch.setattr(answer_mod, "has_key", lambda role="answer": True)
    monkeypatch.setattr(rewrite_mod, "has_key", lambda role="rewrite": True)


def _mock_http_response(content: str, *, status: int = 200) -> httpx.Response:
    req = httpx.Request("POST", "https://fake.local/v1/chat/completions")
    if status != 200:
        return httpx.Response(status, request=req, text="server error")
    body = {
        "model": "qwen3.7-flash",
        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 30},
    }
    return httpx.Response(200, request=req, json=body)


def test_g2_eval_run_generation_failed_rewrite_budget_caps_at_5(monkeypatch):
    """P0 复现回归：run_generation(timing=True) 现场改写失败且无缓存 + 后续生成含 2 次格式重试，
    整题真实 HTTP 调用与 verify.llm_calls / row.llm_calls 均严格 <= 5 次。"""
    h1 = _hit("cl-001", "The fee is 100 euros.")
    h2 = _hit("cl-002", "Deadline is October 15.")
    _setup_fake_eval_env(monkeypatch, [h1], cache_data={})

    # 1(改写 HTTP 500 失败) + 2(gen1 坏 JSON + 合法 partial) + 2(gen2 坏 JSON + 合法 partial 且含 V2 数值错 999) = 5 次
    script = [
        _mock_http_response("", status=500),
        _mock_http_response("not json"),
        _mock_http_response(json.dumps({
            "sufficiency": "partial", "missing": ["deadline"], "missing_core": True, "missing_queries": [],
            "need": [{"tool": "search_more", "query": "payment deadline"}],
            "found": True, "answer": "The fee is 100 euros [1].",
        })),
        _mock_http_response("not json 2"),
        _mock_http_response(json.dumps({
            "sufficiency": "partial", "missing": ["extra"], "missing_core": True, "missing_queries": [],
            "need": [{"tool": "read_section", "source": 1}],
            "found": True, "answer": "The fee is 999 euros [1] and deadline is October 15 [2].",
        })),
    ]
    http_calls = {"n": 0}
    it = iter(script)

    def fake_post(url, **kw):
        http_calls["n"] += 1
        return next(it)

    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setattr(graph_mod, "search_more",
                        lambda ctx, queries, limit=4: ToolResult(hits=[h2], status="ok", info={"ms": 1}))
    read_called = []
    monkeypatch.setattr(graph_mod, "read_section", lambda *a, **kw: read_called.append(True))

    item = {"id": "dev-x1", "question": "What is the fee and deadline?", "as_of": "2026-12-11"}
    rows = eval_answer_mod.run_generation([item], timing=True, engine="agent")
    row = rows["dev-x1"]

    assert http_calls["n"] == 5
    assert read_called == []
    assert row["llm_calls"] == 5
    assert row["verify"]["llm_calls"] == 5
    assert row["verify"]["stop_reason"] == "budget"
    assert len(row["usage_rewrite"]) == 1 and "error" in row["usage_rewrite"][0]
    assert len(row["usage_answer"]) == 4


def test_g2_eval_and_ask_budget_modes_no_double_count(monkeypatch):
    """统一预算口径回归：成功现场改写不重复扣费、纯盘缓存折算 1 次模拟预算（0 实付）、关闭改写记 0、/ask 现场成功与失败均准确记 1。"""
    h1 = _hit("cl-001", "Campus Wi-Fi is eduroam.")
    q = "What is the campus Wi-Fi?"
    full_json = json.dumps({
        "sufficiency": "full", "missing": [], "missing_core": False, "missing_queries": [], "need": [],
        "found": True, "answer": "Campus Wi-Fi is eduroam [1].",
    })
    rw_ok_json = json.dumps({"queries": [{"fr": "wifi campus eduroam", "en": "campus wifi eduroam"}]})

    # (a) 评测 timing=True + 改写成功：改写 1 + 生成 1 = 2（绝不重复算成 3）
    _setup_fake_eval_env(monkeypatch, [h1], cache_data={})
    seq_a = iter([_mock_http_response(rw_ok_json), _mock_http_response(full_json)])
    monkeypatch.setattr(httpx, "post", lambda url, **kw: next(seq_a))
    rows_a = eval_answer_mod.run_generation([{"id": "q1", "question": q}], timing=True, engine="agent")
    assert rows_a["q1"]["llm_calls"] == 2
    assert rows_a["q1"]["verify"]["llm_calls"] == 2
    assert len(rows_a["q1"]["usage_rewrite"]) == 1 and len(rows_a["q1"]["usage_answer"]) == 1

    # (b) 评测 timing=False + 纯盘缓存命中：usage_rewrite 为空（0 实付），折算模拟预算 1 + 生成 1 = 2
    _setup_fake_eval_env(monkeypatch, [h1], cache_data={q: {"variants": ["wifi eduroam"], "source": "llm"}})
    seq_b = iter([_mock_http_response(full_json)])
    monkeypatch.setattr(httpx, "post", lambda url, **kw: next(seq_b))
    rows_b = eval_answer_mod.run_generation([{"id": "q2", "question": q}], timing=False, engine="agent")
    assert rows_b["q2"]["usage_rewrite"] == []
    assert rows_b["q2"]["llm_calls"] == 2
    assert rows_b["q2"]["verify"]["llm_calls"] == 2

    # (c) 评测 use_rewrite=False：改写 0 + 生成 1 = 1
    _setup_fake_eval_env(monkeypatch, [h1], cache_data={})
    seq_c = iter([_mock_http_response(full_json)])
    monkeypatch.setattr(httpx, "post", lambda url, **kw: next(seq_c))
    rows_c = eval_answer_mod.run_generation([{"id": "q3", "question": q}], use_rewrite=False, engine="agent")
    assert rows_c["q3"]["llm_calls"] == 1
    assert rows_c["q3"]["verify"]["llm_calls"] == 1

    # (d) /ask 路径（answer_question 不传 rw）：现场改写成功=2、失败回退（含术语表兜底）=2、均不重复扣费
    rewrite_mod.llm_variants.cache_clear()
    seq_d1 = iter([_mock_http_response(rw_ok_json), _mock_http_response(full_json)])
    monkeypatch.setattr(httpx, "post", lambda url, **kw: next(seq_d1))
    opts = AskOptions(k=6, include_private=False, has_vectors=True, engine="agent")
    res_d1 = answer_question(None, None, lambda: None, "m", q, opts)  # type: ignore[arg-type]
    assert res_d1.answer.verify["llm_calls"] == 2

    rewrite_mod.llm_variants.cache_clear()
    seq_d2 = iter([_mock_http_response("", status=500), _mock_http_response(full_json)])
    monkeypatch.setattr(httpx, "post", lambda url, **kw: next(seq_d2))
    res_d2 = answer_question(None, None, lambda: None, "m", "补考怎么申请？", opts)  # 命中术语表，失败后 source=="glossary"
    assert res_d2.rewrite.source == "glossary"
    assert res_d2.answer.verify["llm_calls"] == 2

    assert rewrite_budget_calls([], False, Rewrite(q, ["v"], "llm")) == 0


def test_g2_eval_run_generation_time_budget_includes_rewrite_and_only_blocks_round_2(monkeypatch):
    """P0 复现回归：run_generation(timing=True) 改写 2s + 两次生成各 3.5s = 9s > 8s 时拦截第 2 轮；
    但第 1 轮前即使已超 8s（改写 5s + 生成1 4s = 9s）也不拦截第 1 轮。"""
    h1 = _hit("cl-001", "Part 1.")
    h2 = _hit("cl-002", "Part 2.")
    _setup_fake_eval_env(monkeypatch, [h1], cache_data={})

    now = {"t": 0.0}
    monkeypatch.setattr(time, "perf_counter", lambda: now["t"])
    monkeypatch.setattr(graph_mod, "search_more",
                        lambda ctx, queries, limit=4: ToolResult(hits=[h2], status="ok", info={"ms": 1}))
    read_called = []
    monkeypatch.setattr(graph_mod, "read_section", lambda *a, **kw: read_called.append(True))

    def make_timed_post(durations: list[float], payloads: list[httpx.Response]):
        idx = {"i": 0}

        def fake_post(url, **kw):
            i = idx["i"]
            idx["i"] += 1
            now["t"] += durations[i]
            return payloads[i]

        return fake_post

    rw_ok = _mock_http_response(json.dumps({"queries": [{"fr": "partie 1", "en": "part 1"}]}))
    gen1_partial = _mock_http_response(json.dumps({
        "sufficiency": "partial", "missing": ["part2"], "missing_core": True, "missing_queries": [],
        "need": [{"tool": "search_more", "query": "part2"}],
        "found": True, "answer": "Part 1 [1].",
    }))
    gen2_partial = _mock_http_response(json.dumps({
        "sufficiency": "partial", "missing": ["part3"], "missing_core": True, "missing_queries": [],
        "need": [{"tool": "read_section", "source": 1}],
        "found": True, "answer": "Part 1 [1] and Part 2 [2].",
    }))

    # 场景 A（Codex 原复现）：改写 2.0s + 生成1 3.5s + 生成2 3.5s = 9.0s > 8.0s → 放行第 1 轮、拦截第 2 轮
    now["t"] = 100.0
    read_called.clear()
    monkeypatch.setattr(httpx, "post", make_timed_post([2.0, 3.5, 3.5], [rw_ok, gen1_partial, gen2_partial]))
    rows_a = eval_answer_mod.run_generation([{"id": "t1", "question": "Parts A?"}], timing=True, engine="agent")
    assert rows_a["t1"]["verify"]["rounds"] == 1
    assert rows_a["t1"]["verify"]["stop_reason"] == "time"
    assert read_called == []

    # 场景 B：改写 5.0s + 生成1 4.0s = 9.0s > 8.0s → 第 1 轮仍放行，第 2 轮被拦截
    now["t"] = 200.0
    read_called.clear()
    monkeypatch.setattr(httpx, "post", make_timed_post([5.0, 4.0, 0.5], [rw_ok, gen1_partial, gen2_partial]))
    rows_b = eval_answer_mod.run_generation([{"id": "t2", "question": "Parts B?"}], timing=True, engine="agent")
    assert rows_b["t2"]["verify"]["rounds"] == 1
    assert rows_b["t2"]["verify"]["stop_reason"] == "time"
    assert read_called == []


def test_g2_answer_question_routes_agent_counts_rewrite_and_keeps_privacy_and_langsmith_off(monkeypatch):
    """端到端验证 answer_question(engine='agent')：改写计入预算、公开隔离传递、LangSmith 强制关闭。"""
    h1 = _hit("cl-001", "Public campus rule.")
    captured: dict[str, Any] = {}

    def fake_retrieve(conn, index, get_embedder, model, q, k, mode, use_rewrite, include_private,
                      has_vectors, rw=None, dedupe=True, versions=False, as_of=None):
        return Result([h1], "hybrid", Rewrite(q, [q, "campus rule"], "llm"))

    def fake_search_more(ctx: ToolCtx, queries, limit=4):
        captured["include_private"] = ctx.include_private
        captured["versions"] = ctx.versions
        captured["as_of"] = ctx.as_of
        return ToolResult(hits=[], status="no_new", info={"ms": 1})

    monkeypatch.setattr(run_mod, "retrieve", fake_retrieve)
    monkeypatch.setattr(graph_mod, "search_more", fake_search_more)
    _patch_llm(monkeypatch, [
        {
            "sufficiency": "partial", "missing": ["detail"], "missing_core": True, "missing_queries": [],
            "need": [{"tool": "search_more", "query": "extra detail"}],
            "found": True, "answer": "Public rule [1].",
        },
    ])

    # 即使外部环境强开 LangSmith，执行后必须强制关闭
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")

    opts = AskOptions(
        k=6, include_private=False, has_vectors=True,
        versions=False, as_of=date(2026, 12, 11), engine="agent",
    )
    res = answer_question(None, None, lambda: None, "bge-m3", "Public rule?", opts)  # type: ignore[arg-type]

    assert os.environ["LANGSMITH_TRACING"] == "false"
    assert os.environ["LANGCHAIN_TRACING_V2"] == "false"
    assert captured == {"include_private": False, "versions": False, "as_of": date(2026, 12, 11)}
    assert res.answer.verify["engine"] == "agent"
    assert res.answer.verify["llm_calls"] == 2  # 改写(source="llm") 1 + 生成 1
    assert res.answer.verify["stop_reason"] == "no_new"


def test_g2_fallback_legacy_error_does_not_leak_sensitive_message(monkeypatch):
    """兜底 retrieve_more 抛异常时，不泄露原始异常消息中的敏感内容。"""
    h1 = _hit("cl-001", "Base info.")
    _patch_llm(monkeypatch, [
        {
            "sufficiency": "partial", "missing": ["more"], "missing_core": True, "missing_queries": ["more"],
            "need": [], "found": True, "answer": "Base info [1].",
        },
    ])

    def boom(qs, limit):
        raise RuntimeError("PRIVATE_SECRET_TOKEN_XYZ_999")

    ans = answer_agent("Base?", [h1], _ctx("Base?", [h1]), more=boom)
    assert ans.verify["stop_reason"] == "error"
    assert ans.verify["tool_calls"][0]["error"] == "RuntimeError"
    assert "PRIVATE_SECRET_TOKEN_XYZ_999" not in str(ans.verify)


# ---------- 5. 临时 PostgreSQL 集成测试（不 mock 工具，真实联调 graph + tools + SQL 隔离） ----------

def test_g2_db_real_read_section_expands_in_place(test_db, monkeypatch):
    """真实调用 read_section 读临时库整节，验证 G2 合并时原位替换旧出处并产出完整回答。"""
    rec, _, _ = _doc("pub1", "en", "root")
    rec = replace(rec, access="public")
    secs = [
        Section("pub1#root", "pub1", None, 0, "root", "pub1", ["pub1"]),
        Section("pub1#h1", "pub1", "pub1#root", 1, "heading", "Fees", ["pub1", "Fees"]),
    ]
    chunks = [
        Chunk("pub1#h1:0", "pub1#h1", 0, "[pub1 › Fees] Standard fee is 200 euros.", "en", 40),
        Chunk("pub1#h1:1", "pub1#h1", 1, "[pub1 › Fees] Exception: scholarship students pay 0 euros.", "en", 58),
    ]
    write_document(test_db, rec, secs, chunks)
    test_db.commit()

    seed = fetch_hits(test_db, [("pub1#h1:0", 0.9)], include_private=False)[0]
    calls = _patch_llm(monkeypatch, [
        {
            "sufficiency": "partial", "missing": ["scholarship exception"], "missing_core": True, "missing_queries": [],
            "need": [{"tool": "read_section", "source": 1}],
            "found": True, "answer": "Standard fee is 200 euros [1], exceptions are not listed.",
        },
        {
            "sufficiency": "full", "missing": [], "missing_core": False, "missing_queries": [], "need": [],
            "found": True, "answer": "Standard fee is 200 euros, and scholarship students pay 0 euros [1].",
        },
    ])
    ctx = ToolCtx(
        conn=test_db, index=None, get_embedder=lambda: None, model="m",  # type: ignore[arg-type]
        question="What is the fee and exception?", rewrite=Rewrite("fee"),
        context=[seed], include_private=False, has_vectors=False,
    )
    ans = answer_agent("What is the fee and exception?", [seed], ctx)
    assert ans.verify["rounds"] == 1
    assert ans.verify["stop_reason"] == "full"
    assert "scholarship students pay 0 euros" in calls[1]["prompt"]
    assert len(ans.context) == 1
    assert "0 euros" in ans.text


def test_g2_db_real_versions_for_public_isolation(fam_db, monkeypatch):
    """真实调用 versions_for 查临时库同族版本，验证公开实例隔离非公开文档且 note 不编号。"""
    old_hit = _db_hit(fam_db, "old")
    calls = _patch_llm(monkeypatch, [
        {
            "sufficiency": "partial", "missing": ["latest edition"], "missing_core": True, "missing_queries": [],
            "need": [{"tool": "lookup_versions", "source": 1}],
            "found": True, "answer": "The previous edition says old content [1].",
        },
        {
            "sufficiency": "full", "missing": [], "missing_core": False, "missing_queries": [], "need": [],
            "found": True, "answer": "The current edition is in doc new [2] (superseding the previous edition [1]).",
        },
    ])
    ctx = ToolCtx(
        conn=fam_db, index=None, get_embedder=lambda: None, model="m",  # type: ignore[arg-type]
        question="What is the current rule?", rewrite=Rewrite("current rule"),
        context=[old_hit], include_private=False, has_vectors=True, versions=False, as_of=TODAY,
    )
    ans = answer_agent("What is the current rule?", [old_hit], ctx)
    assert ans.verify["rounds"] == 1
    assert ans.verify["stop_reason"] == "full"
    assert any(s["doc_id"] == "new" for s in ans.sources)
    assert "secret" not in calls[1]["prompt"]
    assert "secret" not in str(ans.verify)
    assert "【补充说明" in calls[1]["prompt"]
    assert "适用版本：new" in calls[1]["prompt"]

