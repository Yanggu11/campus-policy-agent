"""E2 追问误触发离线审计入口（evals/audit_clarify.py）的单元测试（0 元，不连库、不调模型）。"""
from __future__ import annotations

import json
from datetime import date

import httpx
import pytest

import app.agent.run as run_mod
from app.agent.ambiguity import build_clarify_payload
from app.agent.chat import ChatService
from app.retrieval.hits import Hit
from app.retrieval.pipeline import Result
from app.retrieval.rewrite import Rewrite
from evals import audit_clarify as ac, common, multiturn_offline as offline


def _hit(doc: str, text: str, version: str = "2026-27") -> Hit:
    return Hit(
        chunk_id=f"{doc}#h1:0", score=0.9, text=text, lang="zh", doc_id=doc, title=f"Doc {doc}",
        path=[doc, "s"], page=None, version=version, effective_from=date(2026, 9, 1),
        validity="active", access="public", source_url="https://x.example",
        section_id=f"{doc}#h1", seq=0, chunk_ids=[f"{doc}#h1:0"], version_code="current",
    )


@pytest.fixture
def fake_retrieve(monkeypatch):
    def _ret(conn, idx, emb, model, q, *a, rw=None, **kw):
        rw = rw or Rewrite(original=q, variants=[], source="none")
        if "开学" in q:
            return Result([_hit("cl-002", "Start of semester")], "hybrid", rw)
        return Result([_hit("cl-090", "COMPOSEZ LE 333")], "hybrid", rw)

    monkeypatch.setattr(run_mod, "retrieve", _ret)
    monkeypatch.setattr(run_mod, "retrieve_more", lambda *a, **kw: [])


def _gate(standalone, hits, slots):
    if "开学" in standalone and "school" not in slots:
        return build_clarify_payload("school", ["ENSCL", "ITEEM", "IG2I", "Master"], "zh", rule="T")
    return None


def test_audit_dataset_records_pause_missing_cache_and_zero_threads(fake_retrieve, monkeypatch):
    sentinel = {"calls": 0}

    def boom(*a, **kw):
        sentinel["calls"] += 1
        raise AssertionError("禁止发出任何网络请求")

    monkeypatch.setattr(httpx, "post", boom)
    items = [
        {"id": "dev-001", "type": "fact", "lang": "zh", "private": False, "question": "交换生春季学期什么时候开学？"},
        {"id": "dev-002", "type": "fact", "lang": "zh", "private": False, "question": "Villeneuve 校区急救电话？"},
        {"id": "dev-003", "type": "unanswerable", "lang": "zh", "private": False, "question": "宿舍能养猫吗？"},
    ]
    cache = {
        "交换生春季学期什么时候开学？": {"variants": ["spring start"], "source": "llm"},
        "Villeneuve 校区急救电话？": {"variants": ["villeneuve emergency"], "source": "llm"},
        # dev-003 故意缺缓存
    }
    svc = ChatService(gate_fn=_gate)
    with offline.offline("replay", None, set()) as (guard, _):
        res = ac.audit_dataset(
            svc, None, None, lambda: None, items,
            dataset_name="dev3", profile_name="test-prof", cache=cache,
            include_private=False, version_rules=False, has_vectors=False,
        )
    assert sentinel["calls"] == 0 and guard.blocked_by_role() == {}
    assert res["n_total"] == 3 and res["n_evaluated"] == 2 and res["n_cache_missing"] == 1
    assert [m["id"] for m in res["cache_missing"]] == ["dev-003"]
    assert res["n_paused"] == 1 and res["paused_ids"] == ["dev-001"] and res["paused_by_rule"] == {"T": 1}
    assert res["leftover_threads"]["threads"] == 0 and svc.store.count() == 0
    row_miss = next(r for r in res["rows"] if r["id"] == "dev-003")
    assert row_miss["status"] == "cache_missing" and row_miss["cache_hit"] is False
    # 公开模式不写 question_full
    row_pub = next(r for r in res["rows"] if r["id"] == "dev-001")
    assert "question_full" not in row_pub


def test_audit_dataset_no_rewrite_mode_and_private_redaction(fake_retrieve):
    items = [
        {"id": "vp-01", "type": "version", "lang": "zh", "private": True, "as_of": "2021-10-01",
         "question": "非公开秘密问题内容"},
    ]
    svc = ChatService(gate_fn=_gate)
    res = ac.audit_dataset(
        svc, None, None, lambda: None, items,
        dataset_name="version_dev1", profile_name="no_rewrite", cache=None,
        include_private=True, version_rules=False, has_vectors=False,
    )
    assert res["n_evaluated"] == 1 and res["n_cache_missing"] == 0 and res["n_paused"] == 0
    r0 = res["rows"][0]
    assert r0["rewrite_source"] == "none"
    assert r0["question"] == "[PRIVATE_QUESTION_REDACTED_IN_PUBLIC_LOG]"
    assert r0["question_full"] == "非公开秘密问题内容"
    # 报告输出不含非公开原文
    rep = ac.format_audit_report({
        "index_scope": "全量", "index_chunks": 10, "network_blocked_requests": {},
        "runs": {"v": res},
    })
    assert "非公开秘密问题内容" not in rep


def test_result_path_isolation_and_no_overwrite(tmp_path, monkeypatch):
    pub = ac.result_path(private=False, tag="t1")
    priv = ac.result_path(private=True, tag="t1")
    assert common.PRIVATE_DIR not in pub.parents and common.PRIVATE_DIR in priv.parents
    assert pub.name == priv.name == "e2-clarify-audit-t1.json"

    monkeypatch.setattr(ac, "results_dir", lambda private: tmp_path)
    existing = ac.result_path(private=False, tag="keep")
    existing.write_text('{"keep": true}', encoding="utf-8")
    with pytest.raises(SystemExit, match="不覆盖"):
        ac.main(["--tag", "keep"])
    assert json.loads(existing.read_text(encoding="utf-8")) == {"keep": True}


def test_build_specs_e2_suite():
    specs = ac.build_specs(ac.parse_args(["--private", "--e2-suite"]))
    assert len(specs) == 5
    names = [s[0] for s in specs]
    assert "dev60_deepseek_cache" in names and "dev60_qwen_cache" in names
    assert "version_dev10_deepseek_cache_vrules_off" in names
    assert "version_dev10_no_rewrite_vrules_off" in names
    assert "version_dev10_deepseek_cache_vrules_on" in names


def test_dev_gate_verdict_requires_complete_60_and_never_passes_incomplete_samples():
    # Codex 反例：total=55, evaluated=0, cache_missing=55 必须未判定，绝不输出“通过”
    codex_case = {"dataset": "dev55", "profile": "p", "version_rules": False,
                  "n_total": 55, "n_evaluated": 0, "n_cache_missing": 55, "cache_missing": [],
                  "n_paused": 0, "paused_ids": [], "paused_by_rule": {}, "leftover_threads": {"threads": 0}, "rows": []}
    v0 = ac.evaluate_dev_gate(codex_case)
    assert v0["status"] == "undecided" and v0["pass"] is None
    rep0 = ac.format_audit_report({"index_scope": "公开", "index_chunks": 100, "network_blocked_requests": {}, "runs": {"pub": codex_case}})
    assert "未判定" in rep0 and "：通过" not in rep0

    # 千问组：total=60, evaluated=57, cache_missing=3 → 仍为未判定
    qwen_case = dict(codex_case, dataset="dev60", n_total=60, n_evaluated=57, n_cache_missing=3, n_paused=1)
    assert ac.evaluate_dev_gate(qwen_case)["status"] == "undecided"

    # 公开完整 55 题：非全量 60 题 → 未判定
    pub_full = dict(codex_case, n_total=55, n_evaluated=55, n_cache_missing=0, n_paused=0)
    assert ac.evaluate_dev_gate(pub_full)["status"] == "undecided"

    # 完整 60 题且 0 缺失：≤3 题通过，>3 题超标
    ok60 = dict(codex_case, dataset="dev60", n_total=60, n_evaluated=60, n_cache_missing=0, n_paused=0)
    assert ac.evaluate_dev_gate(ok60)["status"] == "pass" and ac.evaluate_dev_gate(ok60)["pass"] is True
    ok60_edge = dict(ok60, n_paused=3)
    assert ac.evaluate_dev_gate(ok60_edge)["status"] == "pass"
    fail60 = dict(ok60, n_paused=4)
    assert ac.evaluate_dev_gate(fail60)["status"] == "fail" and ac.evaluate_dev_gate(fail60)["pass"] is False
