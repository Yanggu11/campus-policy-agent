"""S6 接口与 SSE 进度流测试：同步 /ask 与 /ask/stream 一致性、真实阶段事件顺序、异常脱敏与公开隔离。"""
from __future__ import annotations

import json
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

import app.agent.run as run
import app.answer as ans
import app.main as main
from pathlib import Path

from app.config import settings
from app.ingest.chunker import Chunk
from app.ingest.manifest import DocRecord
from app.ingest.models import Section
from app.ingest.store import write_document
from app.llm import LLMError, LLMFormatError
from app.retrieval.bm25 import build_index
from app.retrieval.hits import Hit
from app.retrieval.pipeline import Result
from app.retrieval.rewrite import Rewrite
from tests.test_versions import test_db  # noqa: F401


def _hit(cid: str, doc_id: str, text: str, *, sec: str | None = None, access: str = "public",
         validity: str = "active") -> Hit:
    return Hit(
        chunk_id=cid,
        score=0.9,
        text=text,
        lang="en",
        doc_id=doc_id,
        title=f"Doc {doc_id}",
        path=[f"Doc {doc_id}", "Section"],
        page=None,
        version="2026-27",
        effective_from=None,
        validity=validity,
        access=access,
        source_url="https://centralelille.fr/example",
        section_id=sec or f"{doc_id}#h1",
        seq=0,
        chunk_ids=[cid],
    )


def _parse_sse(raw: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if not line or line.startswith(":"):
                continue
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


def _strip_volatile(payload: dict) -> dict:
    """去掉耗时抖动后比较 /ask 与 /ask/stream 最终响应一致性。"""
    out = json.loads(json.dumps(payload))
    out.pop("timing_ms", None)
    v = out.get("verify")
    if isinstance(v, dict):
        v.pop("timing", None)
        for tc in v.get("tool_calls") or []:
            tc.pop("ms", None)
        for tr in v.get("trace") or []:
            tr.pop("ms", None)
            tr.pop("elapsed_s", None)
    return out


class _DummyConn:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _patch_basic_api(monkeypatch, first_hits: list[Hit], more_hits: list[Hit] | None = None):
    monkeypatch.setattr(settings, "deepseek_api_key", "test-key")
    monkeypatch.setattr(settings, "agent_engine", "graph")
    monkeypatch.setattr(settings, "include_private", False)
    monkeypatch.setattr(settings, "version_rules", False)
    monkeypatch.setattr(main, "connect", lambda: _DummyConn())
    monkeypatch.setattr(main, "get_index", lambda: None)
    monkeypatch.setattr(main, "has_embeddings", lambda conn: True)
    rw = Rewrite("CVEC?", ["CVEC?", "CVEC fee"], "llm")
    monkeypatch.setattr(run, "retrieve", lambda *a, **kw: Result(list(first_hits), "hybrid", rw))
    monkeypatch.setattr(run, "retrieve_more", lambda *a, **kw: list(more_hits or []))


@pytest.mark.parametrize("engine", ["legacy", "graph", "agent"])
def test_ask_and_stream_match_for_normal_qa(monkeypatch, engine):
    """普通问答（首轮 full）：同步 /ask 与流式 /ask/stream 最终结果逐字段一致，且阶段事件顺序正确。"""
    hits = [_hit("cl-001#h1:0", "cl-001", "[Doc › CVEC] The CVEC fee is 105 euros.")]
    _patch_basic_api(monkeypatch, hits)

    reply = {"found": True, "answer": "The CVEC fee is 105 euros [1].", "sufficiency": "full", "missing": []}
    monkeypatch.setattr(ans, "chat_json", lambda *a, **kw: dict(reply))

    client = TestClient(main.app)
    sync_resp = client.get("/ask", params={"q": "CVEC?", "engine": engine})
    assert sync_resp.status_code == 200
    sync_data = sync_resp.json()
    assert sync_data["engine"] == engine

    stream_resp = client.get("/ask/stream", params={"q": "CVEC?", "engine": engine})
    assert stream_resp.status_code == 200
    assert stream_resp.headers["content-type"].startswith("text/event-stream")
    events = _parse_sse(stream_resp.text)

    stage_pairs = [(d["stage"], d["status"]) for name, d in events if name == "stage"]
    assert stage_pairs[0:4] == [
        ("retrieve", "start"),
        ("retrieve", "done"),
        ("generate", "start"),
        ("generate", "done"),
    ]
    assert ("check", "start") in stage_pairs and ("check", "done") in stage_pairs
    assert ("check_final", "done") in stage_pairs

    done_events = [d for name, d in events if name == "done"]
    assert len(done_events) == 1
    assert _strip_volatile(done_events[0]) == _strip_volatile(sync_data)
    # 绝不输出任何原始思维链字段
    assert "reasoning_content" not in stream_resp.text


@pytest.mark.parametrize("engine", ["legacy", "graph", "agent"])
def test_stream_retry_and_v3_rewrite_event_order(monkeypatch, engine):
    """补查 + V2 检出问题 + V3 定向重写：SSE 真实按顺序推送每个阶段，与 /ask 一致。"""
    h1 = _hit("cl-001#h1:0", "cl-001", "[Doc › Fees] Registration opens in September.")
    h2 = _hit("cl-002#h2:0", "cl-002", "[Doc › CVEC] The CVEC fee is 105 euros.")
    _patch_basic_api(monkeypatch, [h1], [h2])

    # 若走 agent，mock search_more 返回 h2
    import app.agent.graph as graph
    from app.agent.tools import ToolResult
    monkeypatch.setattr(
        graph, "search_more",
        lambda ctx, qs, limit: ToolResult(hits=[h2], status="ok", info={"ms": 5, "from_base": 0, "from_query": 1}),
    )

    seq = [
        {
            "found": True,
            "answer": "Registration opens in September [1].",
            "sufficiency": "partial",
            "missing": ["CVEC amount"],
            "missing_queries": ["CVEC amount 2026"],
            "need": [{"tool": "search_more", "query": "CVEC amount 2026"}],
        },
        # 第二轮故意写错金额触发 V2 -> V3 重写
        {
            "found": True,
            "answer": "Registration opens in September [1] and CVEC is 999 euros [2].",
            "sufficiency": "full",
            "missing": [],
        },
        # V3 定向重写修正
        {
            "found": True,
            "answer": "Registration opens in September [1] and CVEC is 105 euros [2].",
            "sufficiency": "full",
            "missing": [],
        },
    ]

    def make_llm():
        it = iter(seq)
        return lambda *a, **kw: dict(next(it))

    client = TestClient(main.app)
    monkeypatch.setattr(ans, "chat_json", make_llm())
    sync_data = client.get("/ask", params={"q": "When and how much is CVEC?", "engine": engine}).json()

    monkeypatch.setattr(ans, "chat_json", make_llm())
    stream_resp = client.get("/ask/stream", params={"q": "When and how much is CVEC?", "engine": engine})
    events = _parse_sse(stream_resp.text)

    stage_events = [d for name, d in events if name == "stage"]
    stages = [(d["stage"], d["status"]) for d in stage_events]
    assert ("tools", "start") in stages and ("tools", "done") in stages
    assert ("rewrite", "start") in stages and ("rewrite", "done") in stages
    assert stages.index(("generate", "done")) < stages.index(("tools", "start"))
    assert stages.index(("tools", "done")) < stages.index(("check", "start"))
    assert stages.index(("check", "done")) < stages.index(("rewrite", "start"))
    assert stages.index(("rewrite", "done")) < stages.index(("check_final", "done"))

    tools_done = next(d for d in stage_events if d["stage"] == "tools" and d["status"] == "done")
    assert tools_done["added"] == 1
    assert "search_more" in tools_done["tools"]

    done_data = next(d for name, d in events if name == "done")
    assert done_data["verify"]["rewritten"] is True
    assert _strip_volatile(done_data) == _strip_volatile(sync_data)


def test_stream_agent_active_stop_emits_route_stop_without_tools(monkeypatch):
    """G2 主动 stop：不触发 tools 与二次生成，SSE 推送 route(stop_reason=stop_tool) 并直接完成。"""
    hits = [_hit("cl-001#h1:0", "cl-001", "[Doc › Campus] Student housing overview.")]
    _patch_basic_api(monkeypatch, hits)

    reply = {
        "found": False,
        "answer": "资料中没有提及里尔火锅店推荐。",
        "sufficiency": "none",
        "missing": ["里尔火锅店"],
        "need": [{"tool": "stop", "reason": "out_of_scope"}],
    }
    monkeypatch.setattr(ans, "chat_json", lambda *a, **kw: dict(reply))

    client = TestClient(main.app)
    sync_data = client.get("/ask", params={"q": "里尔哪家火锅好吃？", "engine": "agent"}).json()
    stream_resp = client.get("/ask/stream", params={"q": "里尔哪家火锅好吃？", "engine": "agent"})
    events = _parse_sse(stream_resp.text)

    stage_events = [d for name, d in events if name == "stage"]
    assert not any(d["stage"] == "tools" for d in stage_events)
    route_ev = next(d for d in stage_events if d["stage"] == "route")
    assert route_ev["stop_reason"] == "stop_tool"

    done_data = next(d for name, d in events if name == "done")
    assert done_data["found"] is False
    assert done_data["verify"]["stop_reason"] == "stop_tool"
    assert _strip_volatile(done_data) == _strip_volatile(sync_data)


def test_stream_and_ask_sanitize_exceptions_and_secrets(monkeypatch):
    """异常脱敏：未捕获异常和 LLMError 中的敏感标记绝不泄露到 SSE、/ask 或阶段事件。"""
    secret_sentinel = "SECRET_PRIVATE_KEY_999888_LEAK"
    hits = [_hit("cl-001#h1:0", "cl-001", "[Doc › CVEC] CVEC is 105 euros.")]
    _patch_basic_api(monkeypatch, hits)

    # 1. LLMError 携带敏感信息：/ask 与 /ask/stream 均脱敏，只保留异常类型名
    def boom_llm(*a, **kw):
        raise LLMError(f"HTTPStatusError: Authorization Bearer {secret_sentinel}")

    monkeypatch.setattr(ans, "chat_json", boom_llm)
    client = TestClient(main.app)
    sync_data = client.get("/ask", params={"q": "CVEC?"}).json()
    assert secret_sentinel not in json.dumps(sync_data, ensure_ascii=False)
    assert "HTTPStatusError" in (sync_data["error"] or "")

    stream_resp = client.get("/ask/stream", params={"q": "CVEC?"})
    assert secret_sentinel not in stream_resp.text
    done_data = next(d for name, d in _parse_sse(stream_resp.text) if name == "done")
    assert _strip_volatile(done_data) == _strip_volatile(sync_data)

    # 2. 未捕获后端异常（如数据库/运行时错误含敏感信息）：SSE 推送脱敏 error 事件，不挂起、不泄露原文
    def boom_retrieve(*a, **kw):
        raise RuntimeError(f"db crash with {secret_sentinel}")

    monkeypatch.setattr(run, "retrieve", boom_retrieve)
    err_resp = client.get("/ask/stream", params={"q": "CVEC?"})
    assert err_resp.status_code == 200
    assert secret_sentinel not in err_resp.text
    events = _parse_sse(err_resp.text)
    err_events = [d for name, d in events if name == "error"]
    assert len(err_events) == 1
    assert err_events[0]["code"] == "RuntimeError"
    assert secret_sentinel not in err_events[0]["error"]


@pytest.mark.parametrize("engine", ["legacy", "graph", "agent"])
def test_p0_identifier_like_llm_error_never_leaks_in_ask_or_stream(monkeypatch, engine):
    """P0 回归：LLMError('SENSITIVE_PRIVATE_EXCERPT_999') 类标识符消息绝不被当成可信错误码原样透传。"""
    marker = "SENSITIVE_PRIVATE_EXCERPT_999"
    hits = [_hit("cl-001#h1:0", "cl-001", "[Doc › CVEC] CVEC is 105 euros.")]
    _patch_basic_api(monkeypatch, hits)

    # 1. 直接验证 _sanitize_api_error 白名单拦截
    assert marker not in (main._sanitize_api_error(f"大模型调用失败（{marker}）；下面是检索到的原文") or "")

    # 2. 端到端通过 /ask 和 /ask/stream 复现
    def boom_identifier(*a, **kw):
        raise LLMError(marker)

    monkeypatch.setattr(ans, "chat_json", boom_identifier)
    client = TestClient(main.app)

    sync_resp = client.get("/ask", params={"q": "CVEC?", "engine": engine})
    assert sync_resp.status_code == 200
    assert marker not in sync_resp.text
    sync_data = sync_resp.json()
    assert "大模型调用失败（LLMError）" in (sync_data["error"] or "")

    stream_resp = client.get("/ask/stream", params={"q": "CVEC?", "engine": engine})
    assert stream_resp.status_code == 200
    assert marker not in stream_resp.text
    events = _parse_sse(stream_resp.text)
    assert all(marker not in json.dumps(d, ensure_ascii=False) for _, d in events)
    done_data = next(d for name, d in events if name == "done")
    assert _strip_volatile(done_data) == _strip_volatile(sync_data)


@pytest.mark.parametrize("engine", ["legacy", "graph", "agent"])
def test_p0_format_retry_warning_never_leaks_first_exception_text(monkeypatch, engine):
    """P0 回归：首次抛出含敏感标记的 LLMFormatError 且二次成功时，warnings 与全部 SSE 事件均不泄露原文。"""
    marker = "SENSITIVE_PRIVATE_EXCERPT_999"
    hits = [_hit("cl-001#h1:0", "cl-001", "[Doc › CVEC] CVEC is 105 euros.")]
    _patch_basic_api(monkeypatch, hits)

    def make_flaky():
        n = 0

        def flaky(*a, **kw):
            nonlocal n
            n += 1
            if n == 1:
                raise LLMFormatError(f"JSONDecodeError: {marker}")
            return {"found": True, "answer": "The CVEC fee is 105 euros [1].", "sufficiency": "full", "missing": []}

        return flaky

    client = TestClient(main.app)

    monkeypatch.setattr(ans, "chat_json", make_flaky())
    sync_resp = client.get("/ask", params={"q": "CVEC?", "engine": engine})
    assert sync_resp.status_code == 200
    assert marker not in sync_resp.text
    sync_data = sync_resp.json()
    assert sync_data["found"] is True
    assert any("第一次输出格式有误，已重试一次" in w for w in sync_data["warnings"])
    assert all(marker not in w for w in sync_data["warnings"])

    monkeypatch.setattr(ans, "chat_json", make_flaky())
    stream_resp = client.get("/ask/stream", params={"q": "CVEC?", "engine": engine})
    assert stream_resp.status_code == 200
    assert marker not in stream_resp.text
    events = _parse_sse(stream_resp.text)
    assert all(marker not in json.dumps(d, ensure_ascii=False) for _, d in events)
    done_data = next(d for name, d in events if name == "done")
    assert _strip_volatile(done_data) == _strip_volatile(sync_data)


def test_default_engine_is_graph_with_legacy_rollback_and_invalid_rejected(monkeypatch):
    """默认引擎为 graph；/health 暴露默认引擎名但不含密钥；显式回滚 legacy 与非法 engine 422 均正常。"""
    hits = [_hit("cl-001#h1:0", "cl-001", "[Doc › CVEC] CVEC is 105 euros.")]
    _patch_basic_api(monkeypatch, hits)
    monkeypatch.setattr(ans, "chat_json", lambda *a, **kw: {"found": True, "answer": "105 euros [1].", "sufficiency": "full"})

    client = TestClient(main.app)
    h = client.get("/health").json()
    assert h["agent_engine"] == "graph"
    assert "test-key" not in json.dumps(h)

    r_default = client.get("/ask", params={"q": "CVEC?"}).json()
    assert r_default["engine"] == "graph"

    # 显式查询参数或配置回滚到 legacy 均生效
    r_leg_param = client.get("/ask", params={"q": "CVEC?", "engine": "legacy"}).json()
    assert r_leg_param["engine"] == "legacy"
    monkeypatch.setattr(settings, "agent_engine", "legacy")
    assert client.get("/health").json()["agent_engine"] == "legacy"
    assert client.get("/ask", params={"q": "CVEC?"}).json()["engine"] == "legacy"

    assert client.get("/ask", params={"q": "CVEC?", "engine": "bogus"}).status_code == 422
    assert client.get("/ask/stream", params={"q": "CVEC?", "engine": "bogus"}).status_code == 422


def test_temp_db_public_isolation_across_ask_and_stream(test_db, monkeypatch):  # noqa: F811
    """临时数据库集成测试：公开实例下 /ask 与 /ask/stream 一致，且非公开文档原文绝不出现在事件或回答中。"""
    private_sentinel = "PRIVATE_INTERNAL_EXAM_FORMULA_S6_ONLY"

    pub_rec = DocRecord("pub-s6", "Public CVEC Guide", "html", "en", "public", Path("x"),
                        "https://centralelille.fr/cvec", "", "", local_path="raw/pub-s6.html", sha256="1" * 64)
    pub_sec = Section("pub-s6#h1", "pub-s6", None, 1, "heading", "CVEC", ["Public CVEC Guide", "CVEC"])
    pub_chunks = [
        Chunk("pub-s6#h1:0", "pub-s6#h1", 0, "[Public CVEC Guide › CVEC] CVEC costs 105 euros.", "en", 48),
        Chunk("pub-s6#h1:1", "pub-s6#h1", 1, "[Public CVEC Guide › CVEC] Pay online at cvec.etudiant.gouv.fr.", "en", 63),
        Chunk("pub-s6#h1:2", "pub-s6#h1", 2, "[Public CVEC Guide › Housing] Dormitory registration opens in August.", "en", 69),
    ]
    write_document(test_db, pub_rec, [pub_sec], pub_chunks)

    priv_rec = DocRecord("priv-s6", "Internal Exam Rules", "pdf", "en", "private", Path("x"),
                         "ENT", "", "", local_path="raw/priv-s6.pdf", sha256="2" * 64)
    priv_sec = Section("priv-s6#h1", "priv-s6", None, 1, "heading", "CVEC Exception",
                       ["Internal Exam Rules", "CVEC Exception"])
    priv_chunks = [
        Chunk("priv-s6#h1:0", "priv-s6#h1", 0, f"[Internal Exam Rules › CVEC Exception] CVEC 105 euros {private_sentinel}",
              "en", 95),
    ]
    write_document(test_db, priv_rec, [priv_sec], priv_chunks)
    test_db.commit()

    idx = build_index(test_db, include_private=False)

    @contextmanager
    def fake_connect():
        yield test_db

    monkeypatch.setattr(settings, "deepseek_api_key", "test-key")
    monkeypatch.setattr(settings, "include_private", False)
    monkeypatch.setattr(settings, "version_rules", False)
    monkeypatch.setattr(settings, "agent_engine", "graph")
    monkeypatch.setattr(main, "connect", fake_connect)
    monkeypatch.setattr(main, "get_index", lambda: idx)
    monkeypatch.setattr(main, "has_embeddings", lambda conn: False)

    # 关闭实时改写 LLM 调用，走纯本地 BM25 + 模拟回答 LLM，零外部网络请求
    monkeypatch.setattr("app.retrieval.pipeline.rewrite", lambda q, **kw: Rewrite(q, [q], "none"))

    def fake_llm(prompt, **kw):
        # 验证发给模型的上下文中也绝不含非公开文本
        assert private_sentinel not in prompt
        if "cvec.etudiant.gouv.fr" not in prompt:
            return {
                "found": True,
                "answer": "CVEC costs 105 euros [1].",
                "sufficiency": "partial",
                "missing": ["where to pay"],
                "need": [{"tool": "read_section", "source": 1}],
            }
        return {
            "found": True,
            "answer": "CVEC costs 105 euros and is paid online at cvec.etudiant.gouv.fr [1].",
            "sufficiency": "full",
            "missing": [],
        }

    monkeypatch.setattr(ans, "chat_json", fake_llm)
    client = TestClient(main.app)

    for eng in ("legacy", "graph", "agent"):
        sync_data = client.get("/ask", params={"q": "CVEC 105 euros", "engine": eng}).json()
        stream_resp = client.get("/ask/stream", params={"q": "CVEC 105 euros", "engine": eng})
        assert stream_resp.status_code == 200
        assert private_sentinel not in stream_resp.text
        assert private_sentinel not in json.dumps(sync_data, ensure_ascii=False)
        done_data = next(d for name, d in _parse_sse(stream_resp.text) if name == "done")
        assert _strip_volatile(done_data) == _strip_volatile(sync_data)
        assert done_data["found"] is True and len(done_data["sources"]) >= 1
        assert all(s["access"] == "public" for s in done_data["sources"])
