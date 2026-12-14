"""S2 LangGraph 基线图 G1（app/agent/graph.py）单元测试：等价性、LangSmith 关闭防泄露、图额外耗时。"""
from __future__ import annotations

import json
import os
import statistics
import time
from dataclasses import asdict

import httpx
import pytest
import requests

import app.agent.graph as graph_mod
import app.agent.run as run_mod
import app.answer as answer_mod
import app.llm as llm_mod
from app.agent.graph import answer_graph
from app.answer import Answer, answer_verified
from app.retrieval.hits import Hit
from app.retrieval.pipeline import Result
from app.retrieval.rewrite import Rewrite


def _hit(cid: str, doc: str, text: str, *, validity: str = "active", access: str = "public",
         version_code: str = "", version_note: str = "") -> Hit:
    return Hit(
        chunk_id=cid, score=1.0, text=text, lang="fr", doc_id=doc, title=doc,
        path=[doc, "h1"], page=None, version=None, effective_from=None,
        validity=validity, access=access, source_url="https://example.org",
        section_id=cid.split(":")[0], seq=0, chunk_ids=[cid],
        version_code=version_code, version_note=version_note,
    )


def _strip_timing(ans: Answer) -> dict:
    d = asdict(ans)
    v = dict(d.get("verify") or {})
    timing = dict(v.get("timing") or {})
    # 阶段键集合必须一致，数值允许微秒级计时浮动
    v["timing_keys"] = sorted(timing.keys())
    v.pop("timing", None)
    usage = {}
    for stage, calls in (v.get("usage") or {}).items():
        usage[stage] = [{k: val for k, val in c.items() if k != "seconds"} for c in calls]
    v["usage"] = usage
    d["verify"] = v
    return d


class _FakeLLM:
    """按预设序列返回模拟 JSON 响应并记录完整请求体（用于逐字节比对请求体序列）。"""

    def __init__(self, responses: list[dict | Exception]):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def __call__(self, prompt: str, *, role: str, system: str, max_tokens: int,
                 temperature: float = 0.0, private: bool = False, check=None):
        self.calls.append({
            "role": role,
            "system": system,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "private": private,
        })
        nxt = self.responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        # 模拟 app.llm.chat_json 写入 collect() 与校验
        if check is not None:
            err = check(nxt)
            if err is not None:
                raise llm_mod.LLMFormatError(err)
        llm_mod._record({"role": role, "provider": "mock", "request_model": "mock-m",
                         "model": "mock-m", "prompt": 100, "completion": 20, "seconds": 0.01})
        return nxt


def _run_pair(monkeypatch, responses: list[dict | Exception], hits: list[Hit],
              more_hits: list[Hit] | None = None, **opts):
    monkeypatch.setattr(answer_mod, "has_key", lambda role: True)

    def exec_one(fn):
        fake = _FakeLLM(responses)
        more_calls: list[tuple[list[str], int]] = []
        monkeypatch.setattr(answer_mod, "chat_json", fake)

        def more(qs: list[str], limit: int) -> list[Hit]:
            more_calls.append((list(qs), limit))
            return list(more_hits or [])

        more_fn = None if opts.pop("_no_more", False) else more
        ans = fn("CVEC 要交多少钱？", hits, more_fn, **opts)
        return ans, fake.calls, more_calls

    opts_copy1 = dict(opts)
    opts_copy2 = dict(opts)
    no_more = opts_copy1.pop("_no_more", False)
    opts_copy2.pop("_no_more", False)

    a_leg, req_leg, more_leg = exec_one(answer_verified) if not no_more else (
        _exec_no_more(monkeypatch, answer_verified, responses, hits, opts_copy1)
    )
    a_g1, req_g1, more_g1 = exec_one(answer_graph) if not no_more else (
        _exec_no_more(monkeypatch, answer_graph, responses, hits, opts_copy2)
    )
    return (a_leg, req_leg, more_leg), (a_g1, req_g1, more_g1)


def _exec_no_more(monkeypatch, fn, responses, hits, opts):
    fake = _FakeLLM(responses)
    monkeypatch.setattr(answer_mod, "chat_json", fake)
    ans = fn("CVEC 要交多少钱？", hits, None, **opts)
    return ans, fake.calls, []


# ---------- 1. LangSmith 强制关闭与防泄露 ----------

def test_langsmith_tracing_forced_off_even_when_env_enabled(monkeypatch):
    """即使外部环境开启 LANGSMITH_TRACING=true 并提供 API key，运行图时也绝不向外部上报状态。"""
    from langsmith.utils import tracing_is_enabled

    outbound: list[str] = []

    def block_requests(self, method, url, *a, **kw):
        outbound.append(str(url))
        raise AssertionError(f"Unexpected outbound requests call: {url}")

    def block_httpx(self, request, *a, **kw):
        outbound.append(str(request.url))
        raise AssertionError(f"Unexpected outbound httpx call: {request.url}")

    monkeypatch.setattr(requests.Session, "request", block_requests)
    monkeypatch.setattr(httpx.Client, "send", block_httpx)
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_TRACING_V2", "true")
    monkeypatch.setenv("LANGCHAIN_TRACING", "true")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2_pt_fake_test_key")

    monkeypatch.setattr(answer_mod, "has_key", lambda role: True)
    fake = _FakeLLM([{"sufficiency": "full", "missing": [], "missing_core": False,
                      "missing_queries": [], "found": True, "answer": "CVEC 105 欧元 [1]。"}])
    monkeypatch.setattr(answer_mod, "chat_json", fake)

    priv_hit = _hit("priv#h1:0", "priv-doc", "[Priv] CONFIDENTIAL_INTERNAL_POLICY 105 euros.", access="private")
    ans = answer_graph("CVEC?", [priv_hit], None, v1=True, v23=True)
    assert ans.found is True
    assert outbound == []
    assert os.environ.get("LANGSMITH_TRACING") == "false"
    assert os.environ.get("LANGCHAIN_TRACING_V2") == "false"
    assert tracing_is_enabled() is False


# ---------- 2. G1 与 answer_verified 逐分支等价 ----------

H1 = _hit("cl-070#h6:0", "cl-070", "[CVEC] La CVEC coûte 105 euros par an.")
H2 = _hit("cl-071#h5:0", "cl-071", "[Registration] Administrative registration requires CVEC.")
H_NEW = _hit("cl-002#h1:0", "cl-002", "[Fact Sheet] Deadline is 15 September 2026.")
H_ARCH = _hit("cl-151#h1:0", "cl-151", "[Old Fact Sheet] Fee was 95 euros.", validity="archived")


@pytest.mark.parametrize("name,responses,hits,more_hits,opts", [
    (
        "full_direct",
        [{"sufficiency": "full", "missing": [], "missing_core": False, "missing_queries": [],
          "found": True, "answer": "CVEC 费用为 105 欧元 [1]。"}],
        [H1, H2], [], {"v1": True, "v23": True, "retry": "all", "short_retry": True},
    ),
    (
        "partial_retry_to_full_short",
        [
            {"sufficiency": "partial", "missing": ["截止日期"], "missing_core": True,
             "missing_queries": ["deadline"], "found": True, "answer": "CVEC 为 105 欧元 [1]。"},
            {"sufficiency": "full", "found": True, "answer": "CVEC 为 105 欧元 [1]，截止日期为 2026 年 9 月 15 日 [2]。"},
        ],
        [H1, H2], [H_NEW], {"v1": True, "v23": True, "retry": "all", "short_retry": True},
    ),
    (
        "partial_retry_degrades_to_none_keeps_first",
        [
            {"sufficiency": "partial", "missing": ["退费条件"], "missing_core": True,
             "missing_queries": ["refund"], "found": True, "answer": "CVEC 为 105 欧元 [1]，退费未写明。"},
            {"sufficiency": "none", "found": False, "answer": "没有找到依据。"},
        ],
        [H1], [H_NEW], {"v1": True, "v23": True, "retry": "all", "short_retry": True},
    ),
    (
        "none_retry_still_none",
        [
            {"sufficiency": "none", "missing": ["火锅"], "missing_core": True,
             "missing_queries": ["hotpot"], "found": False, "answer": "资料中没有依据。"},
            {"sufficiency": "none", "found": False, "answer": "补查后仍无依据。"},
        ],
        [H1], [H_NEW], {"v1": True, "v23": True, "retry": "all", "short_retry": False},
    ),
    (
        "partial_retry_no_new_hits",
        [{"sufficiency": "partial", "missing": ["细节"], "missing_core": True,
          "missing_queries": ["details"], "found": True, "answer": "CVEC 为 105 欧元 [1]。"}],
        [H1], [], {"v1": True, "v23": True, "retry": "all", "short_retry": True},
    ),
    (
        "generate_1_error",
        [llm_mod.LLMError("upstream 502")],
        [H1], [H_NEW], {"v1": True, "v23": True, "retry": "all", "short_retry": True},
    ),
    (
        "format_retry_recovers",
        [
            llm_mod.LLMFormatError("bad json"),
            {"sufficiency": "full", "missing": [], "missing_core": False, "missing_queries": [],
             "found": True, "answer": "CVEC 费用为 105 欧元 [1]。"},
        ],
        [H1], [], {"v1": True, "v23": True, "retry": "all", "short_retry": True},
    ),
    (
        "v2_alert_and_v3_rewrite_fixed",
        [
            {"sufficiency": "full", "missing": [], "missing_core": False, "missing_queries": [],
             "found": True, "answer": "CVEC 费用为 999 欧元 [1]。"},
            {"sufficiency": "full", "missing": [], "missing_core": False, "missing_queries": [],
             "found": True, "answer": "CVEC 费用为 105 欧元 [1]。"},
        ],
        [H1], [], {"v1": True, "v23": True, "retry": "all", "short_retry": True},
    ),
    (
        "v2_archived_no_notice_rewrite_still_leaves_warning",
        [
            {"sufficiency": "full", "missing": [], "missing_core": False, "missing_queries": [],
             "found": True, "answer": "费用为 95 欧元 [1]。"},
            {"sufficiency": "full", "missing": [], "missing_core": False, "missing_queries": [],
             "found": True, "answer": "费用仍为 95 欧元 [1]。"},
        ],
        [H_ARCH], [], {"v1": True, "v23": True, "retry": "all", "short_retry": True},
    ),
    (
        "v1_off_v23_on",
        [{"found": True, "answer": "CVEC 费用为 105 欧元 [1]。"}],
        [H1], [H_NEW], {"v1": False, "v23": True, "retry": "all", "short_retry": True},
    ),
    (
        "v1_on_v23_off",
        [{"sufficiency": "full", "missing": [], "missing_core": False, "missing_queries": [],
          "found": True, "answer": "CVEC 费用为 999 欧元 [1]。"}],
        [H1], [], {"v1": True, "v23": False, "retry": "all", "short_retry": True},
    ),
    (
        "retry_none_skips_partial",
        [{"sufficiency": "partial", "missing": ["细节"], "missing_core": True,
          "missing_queries": ["details"], "found": True, "answer": "CVEC 费用为 105 欧元 [1]。"}],
        [H1], [H_NEW], {"v1": True, "v23": True, "retry": "none", "short_retry": True},
    ),
    (
        "retry_key_skips_non_core_partial",
        [{"sufficiency": "partial", "missing": ["联系方式"], "missing_core": False,
          "missing_queries": ["contact"], "found": True, "answer": "CVEC 费用为 105 欧元 [1]。"}],
        [H1], [H_NEW], {"v1": True, "v23": True, "retry": "key", "short_retry": True},
    ),
    (
        "retry_key_runs_on_core_partial",
        [
            {"sufficiency": "partial", "missing": ["截止日"], "missing_core": True,
             "missing_queries": ["deadline"], "found": True, "answer": "CVEC 费用为 105 欧元 [1]。"},
            {"sufficiency": "full", "found": True, "answer": "CVEC 为 105 欧元 [1]，截止日期 9 月 15 日 [2]。"},
        ],
        [H1], [H_NEW], {"v1": True, "v23": True, "retry": "key", "short_retry": True},
    ),
    (
        "more_is_none",
        [{"sufficiency": "partial", "missing": ["截止日"], "missing_core": True,
          "missing_queries": ["deadline"], "found": True, "answer": "CVEC 费用为 105 欧元 [1]。"}],
        [H1], [], {"v1": True, "v23": True, "retry": "all", "short_retry": True, "_no_more": True},
    ),
])
def test_g1_matches_legacy_answer_verified(monkeypatch, name, responses, hits, more_hits, opts):
    (a_leg, req_leg, more_leg), (a_g1, req_g1, more_g1) = _run_pair(monkeypatch, responses, hits, more_hits, **opts)
    assert req_g1 == req_leg, f"[{name}] 请求体序列不一致"
    assert more_g1 == more_leg, f"[{name}] 补检索调用参数不一致"
    assert _strip_timing(a_g1) == _strip_timing(a_leg), f"[{name}] Answer 字段不一致"


def test_g1_invalid_retry_policy_raises():
    with pytest.raises(ValueError, match="未知的补检索策略"):
        answer_graph("q", [H1], None, retry="bad")


def test_run_engine_option_defaults_to_graph_and_preserves_legacy_rollback(monkeypatch):
    opts_def = run_mod.AskOptions.from_settings()
    assert opts_def.engine == "graph"

    called = {}
    rw = Rewrite("q", ["q"], "llm")
    monkeypatch.setattr(run_mod, "retrieve", lambda *a, **kw: Result([H1], "hybrid", rw))
    monkeypatch.setattr(graph_mod, "answer_graph", lambda q, hits, more, **kw: (
        called.update(engine="graph", kw=kw) or Answer("ok [1]", True)
    ))
    monkeypatch.setattr(run_mod, "answer_verified", lambda q, hits, more, **kw: (
        called.update(engine="legacy", kw=kw) or Answer("ok-legacy [1]", True)
    ))

    # 默认走 G1 graph
    opts_g1 = run_mod.AskOptions(k=6, include_private=False, has_vectors=True, retry="key")
    res_g1 = run_mod.answer_question("c", "i", lambda: None, "m", "q", opts_g1, rw=rw)
    assert called["engine"] == "graph" and called["kw"]["retry"] == "key" and res_g1.answer.text == "ok [1]"

    # 显式指定 legacy 仍走独立原实现（回滚与历史基线对照）
    opts_leg = run_mod.AskOptions(k=6, include_private=False, has_vectors=True, engine="legacy", retry="key")
    res_leg = run_mod.answer_question("c", "i", lambda: None, "m", "q", opts_leg, rw=rw)
    assert called["engine"] == "legacy" and called["kw"]["retry"] == "key" and res_leg.answer.text == "ok-legacy [1]"

    with pytest.raises(ValueError, match="未知的编排引擎"):
        run_mod.answer_question("c", "i", lambda: None, "m", "q",
                                run_mod.AskOptions(k=6, include_private=False, has_vectors=True, engine="bad"))  # type: ignore[arg-type]


def test_g1_graph_overhead_p95_under_50ms(monkeypatch):
    """图本身额外耗时（排除模型延迟）P95 应远低于 50 毫秒。"""
    monkeypatch.setattr(answer_mod, "has_key", lambda role: True)
    # 先预热一次图编译
    fake = _FakeLLM([{"sufficiency": "full", "missing": [], "missing_core": False,
                      "missing_queries": [], "found": True, "answer": "CVEC 105 欧元 [1]。"}])
    monkeypatch.setattr(answer_mod, "chat_json", fake)
    answer_graph("q", [H1], None)

    overheads_ms: list[float] = []
    resp = {"sufficiency": "full", "missing": [], "missing_core": False,
            "missing_queries": [], "found": True, "answer": "CVEC 105 欧元 [1]。"}
    for _ in range(40):
        monkeypatch.setattr(answer_mod, "chat_json", _FakeLLM([resp]))
        t0 = time.perf_counter()
        answer_verified("q", [H1], None)
        t_leg = time.perf_counter() - t0

        monkeypatch.setattr(answer_mod, "chat_json", _FakeLLM([resp]))
        t1 = time.perf_counter()
        answer_graph("q", [H1], None)
        t_g1 = time.perf_counter() - t1

        overheads_ms.append(max(0.0, (t_g1 - t_leg) * 1000))

    p95 = statistics.quantiles(overheads_ms, n=20)[18]
    assert p95 < 50.0, f"G1 图额外耗时 P95={p95:.2f}ms 超过 50ms 上限"
