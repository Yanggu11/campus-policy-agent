"""T08-M1 多轮会话骨架与隔离测试。

覆盖全部 6 项 M1 验收标准：
1. 单轮入口拆分（prepare_question + answer_prepared）不改变现有行为；
2. 会话隔离、服务端生成令牌、公开/非公开范围严格隔离；
3. 同一会话并发请求返回 409（跨会话不阻塞）、TTL 过期、显式删除、LRU 淘汰；
4. 20 轮后验证有界最近 8 轮（无回答正文）与 InMemorySaver 真实 checkpoint 数量及清理结果；
   覆盖 interrupt 暂停、恢复（不重检索）、重复恢复拒絶、换题取消旧追问、索引刷新废弃旧追问；
5. 会话令牌绝不进入 URL 或日志，且复用 S6 异常脱敏与 LangSmith 强关；
6. 首轮无历史且关闭追问时，C1 与 G1 在 60 题确定性模拟模型下请求体序列、回答、引用与分支 60/60 一致。
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from contextlib import contextmanager
from dataclasses import asdict
from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.agent.chat as chat_mod
import app.agent.run as run_mod
import app.answer as ans_mod
import app.main as main
import app.retrieval.rewrite as rw_mod
from app.agent.chat import ChatService, InvalidResumeError, SessionBusyError
from app.agent.run import AskOptions, answer_prepared, answer_question, prepare_question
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
         version_code: str = "current") -> Hit:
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
        effective_from=date(2026, 9, 1),
        validity="active",
        access=access,
        source_url="https://centralelille.fr/example",
        section_id=sec or f"{doc_id}#h1",
        seq=0,
        chunk_ids=[cid],
        version_code=version_code,
    )


class _DummyConn:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _strip_timing(verify: dict) -> dict:
    v = json.loads(json.dumps(verify))
    v["timing_keys"] = sorted((v.get("timing") or {}).keys())
    v.pop("timing", None)
    for stage, calls in (v.get("usage") or {}).items():
        v["usage"][stage] = [{k: val for k, val in c.items() if k != "seconds"} for c in calls]
    if isinstance(v.get("trace"), list):
        v["trace"] = [
            {k: val for k, val in entry.items() if k not in ("ms", "elapsed_s")}
            if isinstance(entry, dict) else entry
            for entry in v["trace"]
        ]
    if isinstance(v.get("tool_calls"), list):
        v["tool_calls"] = [
            {k: val for k, val in tc.items() if k != "ms"}
            if isinstance(tc, dict) else tc
            for tc in v["tool_calls"]
        ]
    return v


def _patch_chat_env(monkeypatch, hits: list[Hit], more_hits: list[Hit] | None = None, *, include_private: bool = False):
    monkeypatch.setattr(settings, "deepseek_api_key", "test-key")
    # 多轮改写默认走“模型不可用”降级分支（与无密钥环境一致），由模拟调用替代真实网络请求；
    # 成功分支由 test_history_rewrite_mock_success_and_degradation_paths 等用例单独覆盖。
    def offline_rewrite_chat_json(*a, **kw):
        raise LLMError("mock: rewrite model unavailable")

    monkeypatch.setattr(rw_mod, "chat_json", offline_rewrite_chat_json)
    monkeypatch.setattr(settings, "include_private", include_private)
    monkeypatch.setattr(settings, "version_rules", False)
    monkeypatch.setattr(settings, "agent_engine", "graph")
    monkeypatch.setattr(main, "connect", lambda: _DummyConn())
    monkeypatch.setattr(main, "get_index", lambda: None)
    monkeypatch.setattr(main, "has_embeddings", lambda conn: True)
    monkeypatch.setattr(main, "_index_epoch", 0)
    monkeypatch.setattr(
        run_mod, "retrieve",
        lambda conn, idx, emb, model, q, *a, **kw: Result(list(hits), "hybrid", Rewrite(q, [q, f"{q} fr"], "llm")),
    )
    monkeypatch.setattr(run_mod, "retrieve_more", lambda *a, **kw: list(more_hits or []))


# ---------- 1. 单轮入口拆分不改变现有行为 ----------

@pytest.mark.parametrize("engine", ["legacy", "graph", "agent"])
def test_split_prepare_and_answer_matches_answer_question(monkeypatch, engine):
    h1 = _hit("cl-001#h1:0", "cl-001", "[Doc › CVEC] The CVEC fee is 105 euros.")
    _patch_chat_env(monkeypatch, [h1])

    reply = {"found": True, "answer": "The CVEC fee is 105 euros [1].", "sufficiency": "full", "missing": []}
    monkeypatch.setattr(ans_mod, "chat_json", lambda *a, **kw: dict(reply))

    opts = AskOptions(k=6, include_private=False, has_vectors=True, engine=engine)
    ev_combined: list[dict] = []
    ev_split: list[dict] = []

    r1 = answer_question(None, None, lambda: None, "m", "CVEC?", opts, on_event=ev_combined.append)  # type: ignore[arg-type]
    prep = prepare_question(None, None, lambda: None, "m", "CVEC?", opts, on_event=ev_split.append)  # type: ignore[arg-type]
    r2 = answer_prepared(None, None, lambda: None, "m", prep, opts, on_event=ev_split.append)  # type: ignore[arg-type]

    assert r1.answer.text == r2.answer.text
    assert r1.answer.found == r2.answer.found
    assert r1.answer.sources == r2.answer.sources
    assert r1.answer.warnings == r2.answer.warnings
    assert _strip_timing(r1.answer.verify) == _strip_timing(r2.answer.verify)
    assert [(e["stage"], e["status"]) for e in ev_combined] == [(e["stage"], e["status"]) for e in ev_split]


# ---------- 2. 会话隔离与公开/非公开范围隔离 ----------

def test_session_isolation_and_public_private_scope_isolation(monkeypatch):
    h1 = _hit("cl-001#h1:0", "cl-001", "[Doc › CVEC] CVEC is 105 euros.")
    _patch_chat_env(monkeypatch, [h1], include_private=True)
    monkeypatch.setattr(ans_mod, "chat_json", lambda *a, **kw: {
        "found": True, "answer": "CVEC is 105 euros [1].", "sufficiency": "full", "missing": [],
    })

    svc = ChatService()
    monkeypatch.setattr(main, "chat_service", svc)
    client = TestClient(main.app)

    # 客户端伪造未知 session_id：服务端绝不采纳，自动签发新令牌并标记 session_reset=True
    r_priv = client.post("/chat", json={"message": "CVEC?", "session_id": "client-forged-id"}).json()
    priv_sid = r_priv["session_id"]
    assert priv_sid != "client-forged-id" and r_priv["session_reset"] is True and r_priv["turn"] == 1

    # 同 scope 续聊：保留同一会话，turn 递增
    r_priv2 = client.post("/chat", json={"message": "Still 105?", "session_id": priv_sid}).json()
    assert r_priv2["session_id"] == priv_sid and r_priv2["session_reset"] is False and r_priv2["turn"] == 2

    # 切换到公开实例（include_private=False）：拿非公开 session_id 既读不到也不能删除
    monkeypatch.setattr(settings, "include_private", False)
    assert svc.store.get_snapshot("pub", priv_sid) is None
    assert svc.store.get_snapshot("priv", priv_sid) is not None

    # 公开实例 DELETE 非公开会话返回 deleted=False，且不影响原非公开会话
    del_cross = client.delete("/chat", headers={"X-Chat-Session": priv_sid})
    assert del_cross.status_code == 200 and del_cross.json() == {"deleted": False}
    assert svc.store.get_snapshot("priv", priv_sid) is not None

    # 公开实例带非公开 session_id 提问：不会继承非公开会话，自动签发新的公开会话
    r_pub = client.post("/chat", json={"message": "CVEC?", "session_id": priv_sid}).json()
    pub_sid = r_pub["session_id"]
    assert pub_sid != priv_sid and r_pub["session_reset"] is True and r_pub["turn"] == 1

    # 同范围不同会话彼此完全隔离
    r_pub_b = client.post("/chat", json={"message": "Other session"}).json()
    assert r_pub_b["session_id"] != pub_sid
    assert len(svc.store.get_snapshot("pub", pub_sid).turns) == 1
    assert len(svc.store.get_snapshot("pub", r_pub_b["session_id"]).turns) == 1


# ---------- 3. 并发请求 409、TTL 过期、删除与 LRU 淘汰 ----------

def test_same_session_concurrency_returns_409_while_other_session_succeeds(monkeypatch):
    h1 = _hit("cl-001#h1:0", "cl-001", "[Doc › CVEC] CVEC is 105 euros.")
    _patch_chat_env(monkeypatch, [h1])

    entered = threading.Event()
    release = threading.Event()

    def slow_llm(prompt, **kw):
        if "SLOW_TURN" in prompt:
            entered.set()
            release.wait(timeout=5.0)
        return {"found": True, "answer": "CVEC is 105 euros [1].", "sufficiency": "full", "missing": []}

    monkeypatch.setattr(ans_mod, "chat_json", slow_llm)
    svc = ChatService()
    monkeypatch.setattr(main, "chat_service", svc)
    client = TestClient(main.app)

    sid_a = client.post("/chat", json={"message": "init A"}).json()["session_id"]
    sid_b = client.post("/chat", json={"message": "init B"}).json()["session_id"]

    res_a1: dict = {}

    def worker_a():
        res_a1["resp"] = client.post("/chat", json={"message": "SLOW_TURN", "session_id": sid_a})

    t = threading.Thread(target=worker_a)
    t.start()
    assert entered.wait(timeout=3.0)

    # 同一会话 A 并发请求：立即返回 409
    r_busy = client.post("/chat", json={"message": "concurrent A", "session_id": sid_a})
    assert r_busy.status_code == 409
    # 并发期间删除会话 A 也返回 409
    r_del_busy = client.delete("/chat", headers={"X-Chat-Session": sid_a})
    assert r_del_busy.status_code == 409

    # 另一会话 B 完全不受阻塞，正常 200
    r_b = client.post("/chat", json={"message": "fast B", "session_id": sid_b})
    assert r_b.status_code == 200 and r_b.json()["session_id"] == sid_b

    release.set()
    t.join(timeout=5.0)
    assert res_a1["resp"].status_code == 200


def test_expiry_delete_and_lru_eviction_clean_paused_checkpoints(monkeypatch):
    h1 = _hit("cl-001#h1:0", "cl-001", "[Doc › Calendar] Spring term dates differ by school.")
    _patch_chat_env(monkeypatch, [h1])
    monkeypatch.setattr(ans_mod, "chat_json", lambda *a, **kw: {
        "found": True, "answer": "Spring dates [1].", "sufficiency": "full", "missing": [],
    })

    now = [1000.0]

    def gate_always_pause(q, hits, slots):
        return {
            "slot": "school",
            "question": "Which school are you in?",
            "options": [
                {"value": "ITEEM", "label": "ITEEM"},
                {"value": "IG2I", "label": "IG2I"},
                {"value": "all", "label": "全部列出"},
            ],
        }

    svc = ChatService(max_sessions=2, ttl_seconds=60.0, clock=lambda: now[0], gate_fn=gate_always_pause)
    monkeypatch.setattr(main, "chat_service", svc)
    client = TestClient(main.app)

    # 1. 创建会话 1 并暂停：InMemorySaver 存在 1 个线程
    r1 = client.post("/chat", json={"message": "Spring start?", "enable_clarify": True}).json()
    sid1 = r1["session_id"]
    assert r1["status"] == "clarify"
    assert svc.checkpoint_stats()["threads"] == 1

    # 2. 创建会话 2 并暂停：共 2 个暂停线程（达到 max_sessions=2）
    now[0] += 5.0
    r2 = client.post("/chat", json={"message": "Spring start 2?", "enable_clarify": True}).json()
    sid2 = r2["session_id"]
    assert r2["status"] == "clarify"
    assert svc.checkpoint_stats()["threads"] == 2

    # 3. 创建会话 3（普通完成）：触发 LRU 淘汰最久未用的会话 1，同时 delete_thread 清理会话 1 的暂停快照
    now[0] += 5.0
    r3 = client.post("/chat", json={"message": "CVEC?", "enable_clarify": False}).json()
    sid3 = r3["session_id"]
    assert r3["status"] == "completed"
    assert svc.store.get_snapshot("pub", sid1) is None
    assert svc.store.get_snapshot("pub", sid2) is not None
    assert svc.store.get_snapshot("pub", sid3) is not None
    # 会话 1 已淘汰清理，会话 3 完成已清理，仅剩会话 2 的 1 个暂停线程
    assert svc.checkpoint_stats()["threads"] == 1

    # 4. 显式 DELETE 会话 2（请求头传令牌）：删除并清空剩余 checkpoint
    del2 = client.delete("/chat", headers={"X-Chat-Session": sid2})
    assert del2.status_code == 200 and del2.json() == {"deleted": True}
    assert svc.checkpoint_stats() == {"threads": 0, "checkpoints": 0, "writes": 0, "blobs": 0}

    # 5. 创建会话 4 暂停，推进时钟超过 TTL（60s），触发过期清理
    now[0] += 5.0
    r4 = client.post("/chat", json={"message": "Spring start 4?", "enable_clarify": True}).json()
    sid4 = r4["session_id"]
    assert svc.checkpoint_stats()["threads"] == 1

    now[0] += 120.0
    # 尝试恢复已过期的会话 4：返回 409 且 checkpoint 已全部清理
    r_exp = client.post("/chat", json={"session_id": sid4, "clarify_choice": "ITEEM", "pending_id": r4["pending_id"]})
    assert r_exp.status_code == 409
    assert svc.checkpoint_stats() == {"threads": 0, "checkpoints": 0, "writes": 0, "blobs": 0}


# ---------- 4. 20 轮 checkpoint 数量、有界 8 轮（无回答正文）与暂停恢复/取消/刷新 ----------

def test_20_turns_bounded_history_no_answer_body_and_zero_leftover_checkpoints(monkeypatch):
    h1 = _hit("cl-001#h1:0", "cl-001", "[Doc › CVEC] CVEC is 105 euros.")
    _patch_chat_env(monkeypatch, [h1])

    def fake_llm(prompt, **kw):
        return {
            "found": True,
            "answer": "UNIQUE_ANSWER_BODY_MUST_NOT_BE_STORED_IN_TURNS [1].",
            "sufficiency": "full",
            "missing": [],
        }

    monkeypatch.setattr(ans_mod, "chat_json", fake_llm)
    svc = ChatService()
    monkeypatch.setattr(main, "chat_service", svc)
    client = TestClient(main.app)

    sid = None
    for i in range(1, 21):
        resp = client.post("/chat", json={"message": f"Question {i}?", "session_id": sid})
        assert resp.status_code == 200
        data = resp.json()
        sid = data["session_id"]
        assert data["turn"] == i
        assert data["status"] == "completed"

    # 20 轮结束后：
    # 1) 有界会话表严格仅保留最近 8 轮（第 13–20 轮）
    rec = svc.store.get_snapshot("pub", sid)
    assert rec is not None
    assert [t.turn for t in rec.turns] == list(range(13, 21))
    # 2) 不保存回答正文，仅保留用户问句、条件和引用元数据
    turns_dump = json.dumps([asdict(t) for t in rec.turns], ensure_ascii=False)
    assert "UNIQUE_ANSWER_BODY_MUST_NOT_BE_STORED_IN_TURNS" not in turns_dump
    for t in rec.turns:
        assert not hasattr(t, "answer") and not hasattr(t, "answer_head")
        assert len(t.citations) == 1
        assert set(t.citations[0]) == {"doc_id", "chunk_ids", "content_hash", "version_code", "citation", "index_epoch"}
    # 3) InMemorySaver 实际快照、writes、blobs 全部为 0（不依赖未实现的 prune）
    assert svc.checkpoint_stats() == {"threads": 0, "checkpoints": 0, "writes": 0, "blobs": 0}


def test_interrupt_resume_reuses_hits_and_handles_invalid_cancel_and_reload(monkeypatch):
    h1 = _hit("cl-002#h1:0", "cl-002", "[Fact Sheet] ITEEM spring starts 2027-02-08; IG2I starts 2027-01-18.")
    _patch_chat_env(monkeypatch, [h1])

    retrieve_calls = []

    def count_retrieve(conn, idx, emb, model, q, *a, **kw):
        retrieve_calls.append(q)
        return Result([h1], "hybrid", Rewrite(q, [q], "llm"))

    monkeypatch.setattr(run_mod, "retrieve", count_retrieve)

    llm_prompts: list[str] = []

    def fake_llm(prompt, **kw):
        llm_prompts.append(prompt)
        return {"found": True, "answer": "ITEEM starts on 2027-02-08 [1].", "sufficiency": "full", "missing": []}

    monkeypatch.setattr(ans_mod, "chat_json", fake_llm)

    def gate_school(q, hits, slots):
        if "school" in slots:
            return None
        return {
            "slot": "school",
            "question": "Which school?",
            "options": [
                {"value": "ITEEM", "label": "ITEEM"},
                {"value": "IG2I", "label": "IG2I"},
                {"value": "all", "label": "全部列出"},
            ],
        }

    svc = ChatService(gate_fn=gate_school)
    monkeypatch.setattr(main, "chat_service", svc)
    client = TestClient(main.app)

    # A. 触发暂停：检索 1 次，生成 LLM 0 次，保留 1 个执行线程
    r_pause = client.post("/chat", json={"message": "Spring start?", "enable_clarify": True}).json()
    sid = r_pause["session_id"]
    pid = r_pause["pending_id"]
    assert r_pause["status"] == "clarify"
    assert len(retrieve_calls) == 1 and len(llm_prompts) == 0
    assert svc.checkpoint_stats()["threads"] == 1

    # 非法选项返回 400、不匹配或缺失 pending_id 返回 409，暂停线程均不被消耗
    assert client.post("/chat", json={"session_id": sid, "clarify_choice": "HACKED", "pending_id": pid}).status_code == 400
    assert client.post("/chat", json={"session_id": sid, "clarify_choice": "ITEEM", "pending_id": "wrong"}).status_code == 409
    assert client.post("/chat", json={"session_id": sid, "clarify_choice": "ITEEM"}).status_code == 409
    assert svc.checkpoint_stats()["threads"] == 1

    # B. 合法恢复：不重新检索（仍为 1 次），只做 1 次生成，记录 clarify 槽位，完成后清空线程
    r_res = client.post("/chat", json={"session_id": sid, "clarify_choice": "ITEEM", "pending_id": pid})
    assert r_res.status_code == 200
    res_data = r_res.json()
    assert res_data["status"] == "completed" and res_data["found"] is True
    assert res_data["slots"]["school"] == {"value": "ITEEM", "source": "clarify", "turn": 1}
    assert len(retrieve_calls) == 1 and len(llm_prompts) == 1
    assert "school=ITEEM" in llm_prompts[0]
    assert svc.checkpoint_stats() == {"threads": 0, "checkpoints": 0, "writes": 0, "blobs": 0}

    # 重复恢复同一追问：拒绝（409）
    assert client.post("/chat", json={"session_id": sid, "clarify_choice": "ITEEM", "pending_id": pid}).status_code == 409

    # C. 换题取消旧追问：绝不自动生成旧答案，立即清理旧线程
    r_p2 = client.post("/chat", json={"message": "Another ambiguous?", "enable_clarify": True}).json()
    sid2 = r_p2["session_id"]
    assert r_p2["status"] == "clarify" and svc.checkpoint_stats()["threads"] == 1
    before_llm = len(llm_prompts)
    r_switch = client.post("/chat", json={"message": "New topic CVEC", "session_id": sid2, "enable_clarify": False}).json()
    assert r_switch["status"] == "completed" and r_switch["cancelled_pending"] is True
    assert len(llm_prompts) == before_llm + 1  # 只为新问题调用一次，不为旧问题生成
    assert "New topic CVEC" in llm_prompts[-1]
    assert svc.checkpoint_stats() == {"threads": 0, "checkpoints": 0, "writes": 0, "blobs": 0}

    # D. /index/reload 递增 index_epoch 后，原暂停追问作废（409）并清理线程
    r_p3 = client.post("/chat", json={"message": "Third ambiguous?", "enable_clarify": True}).json()
    sid3, pid3 = r_p3["session_id"], r_p3["pending_id"]
    assert svc.checkpoint_stats()["threads"] == 1
    monkeypatch.setattr(main, "_index_epoch", 1)
    r_stale = client.post("/chat", json={"session_id": sid3, "clarify_choice": "ITEEM", "pending_id": pid3})
    assert r_stale.status_code == 409
    assert svc.checkpoint_stats() == {"threads": 0, "checkpoints": 0, "writes": 0, "blobs": 0}


# ---------- 5. 会话令牌不进 URL 与日志 + LangSmith 强关 + S6 脱敏复用 ----------

def test_session_token_never_in_url_or_logs_and_errors_sanitized(monkeypatch, caplog, capsys):
    h1 = _hit("cl-001#h1:0", "cl-001", "[Doc › CVEC] CVEC is 105 euros.")
    _patch_chat_env(monkeypatch, [h1])

    # 路由表绝不存在 /chat/{id} 路径参数
    route_paths = {getattr(r, "path", "") for r in main.app.routes}
    assert "/chat" in route_paths
    assert not any(p.startswith("/chat/{") for p in route_paths)

    # 即使外部强制开启 LangSmith，调用 /chat 后仍保持关闭
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGCHAIN_TRACING_V2"] = "true"

    marker = "SENSITIVE_PRIVATE_EXCERPT_999"
    calls = {"n": 0}

    def flaky_then_err(*a, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise LLMFormatError(f"JSONDecodeError: {marker}")
        if calls["n"] == 2:
            return {"found": True, "answer": "CVEC is 105 euros [1].", "sufficiency": "full", "missing": []}
        raise LLMError(marker)

    monkeypatch.setattr(ans_mod, "chat_json", flaky_then_err)
    svc = ChatService()
    monkeypatch.setattr(main, "chat_service", svc)
    client = TestClient(main.app)

    # URL 查询参数带 session_id 直接 400 拒绝
    assert client.post("/chat?session_id=tok123", json={"message": "CVEC?"}).status_code == 400
    assert client.delete("/chat?session_id=tok123").status_code == 400

    with caplog.at_level(logging.DEBUG):
        r1 = client.post("/chat", json={"message": "CVEC?"})
        assert r1.status_code == 200
        assert marker not in r1.text
        sid = r1.json()["session_id"]

        r2 = client.post("/chat", json={"message": "CVEC again?", "session_id": sid})
        assert r2.status_code == 200
        assert marker not in r2.text
        assert "LLMError" in (r2.json()["error"] or "")

        r_del = client.request("DELETE", "/chat", json={"session_id": sid})
        assert r_del.status_code == 200 and r_del.json() == {"deleted": True}

    assert os.environ["LANGSMITH_TRACING"] == "false"
    assert os.environ["LANGCHAIN_TRACING_V2"] == "false"

    captured = capsys.readouterr()
    assert sid not in caplog.text
    assert sid not in captured.out and sid not in captured.err


# ---------- 6. 第一轮无历史且关闭追问时，C1 与 G1 在 60 题模拟请求序列完全一致 ----------

def test_c1_first_turn_matches_g1_request_sequence_on_60_items(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "test-key")
    monkeypatch.setattr(settings, "include_private", False)
    monkeypatch.setattr(settings, "version_rules", False)

    h1 = _hit("cl-001#h1:0", "cl-001", "[Doc › CVEC] The CVEC fee is 105 euros for 2026-27.")
    h2 = _hit("cl-002#h2:0", "cl-002", "[Doc › Card] Replacement student card costs 10 euros at Scolarite.")

    def fake_retrieve(conn, idx, emb, model, q, *a, **kw):
        return Result([h1], "hybrid", Rewrite(q, [q, f"{q} fr"], "llm"))

    def fake_more(conn, idx, emb, model, q, rw, queries, *a, **kw):
        return [h2]

    monkeypatch.setattr(run_mod, "retrieve", fake_retrieve)
    monkeypatch.setattr(run_mod, "retrieve_more", fake_more)

    def make_deterministic_llm(req_log: list[str]):
        def fake_chat_json(prompt, *, role="answer", system="", max_tokens=3000, temperature=0.0, **kw):
            raw = json.dumps(
                {"role": role, "system": system, "prompt": prompt, "max_tokens": max_tokens, "temperature": temperature},
                ensure_ascii=False, sort_keys=True,
            )
            h = hashlib.sha256(raw.encode("utf-8")).hexdigest()
            req_log.append(h)

            is_rewrite = "【需要修改的地方】" in prompt
            is_short = "missing_queries" not in system
            bucket = int(h[:4], 16) % 5
            if is_rewrite:
                return {"found": True, "answer": "CVEC is 105 euros [1].", "sufficiency": "full", "missing": []}
            if is_short:
                if bucket == 0:
                    return {"found": False, "answer": "Not found.", "sufficiency": "none"}
                return {"found": True, "answer": "CVEC is 105 euros [1] and card is 10 euros [2].", "sufficiency": "full"}
            if bucket in (0, 1):
                return {"found": True, "answer": "CVEC is 105 euros [1].", "sufficiency": "full", "missing": []}
            if bucket == 2:
                return {"found": True, "answer": "CVEC is 105 euros [1].", "sufficiency": "partial",
                        "missing": ["card"], "missing_queries": ["replacement card"]}
            if bucket == 3:
                return {"found": False, "answer": "Not found.", "sufficiency": "none",
                        "missing": ["all"], "missing_queries": ["card fee"]}
            # 触发 V2 报警 -> V3 定向重写
            return {"found": True, "answer": "CVEC is 99999 euros [1].", "sufficiency": "full", "missing": []}

        return fake_chat_json

    svc = ChatService()
    opts = AskOptions(k=6, include_private=False, has_vectors=True, as_of=date(2026, 12, 14), engine="graph")

    mismatches = []
    for i in range(60):
        q = f"Campus policy question #{i}: CVEC and student card rules?"
        g1_reqs: list[str] = []
        monkeypatch.setattr(ans_mod, "chat_json", make_deterministic_llm(g1_reqs))
        r_g1 = answer_question(None, None, lambda: None, "m", q, opts)  # type: ignore[arg-type]

        c1_reqs: list[str] = []
        monkeypatch.setattr(ans_mod, "chat_json", make_deterministic_llm(c1_reqs))
        r_c1 = svc.send_message(None, None, lambda: None, "m", q, opts, enable_clarify=False)  # type: ignore[arg-type]

        if (
            g1_reqs != c1_reqs
            or r_g1.answer.text != r_c1.answer
            or r_g1.answer.found != r_c1.found
            or r_g1.answer.sources != r_c1.sources
            or r_g1.answer.warnings != r_c1.warnings
            or _strip_timing(r_g1.answer.verify) != _strip_timing(r_c1.verify)
        ):
            mismatches.append(i)

    assert mismatches == []
    assert svc.checkpoint_stats() == {"threads": 0, "checkpoints": 0, "writes": 0, "blobs": 0}


# ---------- 7. 临时数据库集成测试：公开 /chat 严格隔离非公开文档 ----------

def test_temp_db_chat_public_isolation(test_db, monkeypatch):  # noqa: F811
    private_sentinel = "PRIVATE_CHAT_M1_SECRET_FORMULA"

    pub_rec = DocRecord("pub-m1", "Public CVEC Guide", "html", "en", "public", Path("x"),
                        "https://centralelille.fr/cvec", "", "", local_path="raw/pub-m1.html", sha256="a" * 64)
    pub_sec = Section("pub-m1#h1", "pub-m1", None, 1, "heading", "CVEC", ["Public CVEC Guide", "CVEC"])
    pub_chunks = [
        Chunk("pub-m1#h1:0", "pub-m1#h1", 0, "[Public CVEC Guide › CVEC] CVEC costs 105 euros.", "en", 48),
        Chunk("pub-m1#h1:1", "pub-m1#h1", 1, "[Public CVEC Guide › Info] Registration opens in September.", "en", 59),
        Chunk("pub-m1#h1:2", "pub-m1#h1", 2, "[Public CVEC Guide › Housing] Campus dormitories open in August.", "en", 64),
    ]
    write_document(test_db, pub_rec, [pub_sec], pub_chunks)

    priv_rec = DocRecord("priv-m1", "Internal Rules", "pdf", "en", "private", Path("x"),
                         "ENT", "", "", local_path="raw/priv-m1.pdf", sha256="b" * 64)
    priv_sec = Section("priv-m1#h1", "priv-m1", None, 1, "heading", "Secret", ["Internal Rules", "Secret"])
    priv_chunks = [Chunk("priv-m1#h1:0", "priv-m1#h1", 0, f"[Internal Rules › Secret] CVEC {private_sentinel}", "en", 75)]
    write_document(test_db, priv_rec, [priv_sec], priv_chunks)
    test_db.commit()

    idx = build_index(test_db, include_private=False)

    @contextmanager
    def fake_connect():
        yield test_db

    monkeypatch.setattr(settings, "deepseek_api_key", "test-key")
    monkeypatch.setattr(settings, "include_private", False)
    monkeypatch.setattr(settings, "version_rules", False)
    monkeypatch.setattr(main, "connect", fake_connect)
    monkeypatch.setattr(main, "get_index", lambda: idx)
    monkeypatch.setattr(main, "has_embeddings", lambda conn: False)
    monkeypatch.setattr("app.retrieval.pipeline.rewrite", lambda q, **kw: Rewrite(q, [q], "none"))

    def fake_llm(prompt, **kw):
        assert private_sentinel not in prompt
        return {"found": True, "answer": "CVEC costs 105 euros [1].", "sufficiency": "full", "missing": []}

    monkeypatch.setattr(ans_mod, "chat_json", fake_llm)
    svc = ChatService()
    monkeypatch.setattr(main, "chat_service", svc)

    client = TestClient(main.app)
    resp = client.post("/chat", json={"message": "CVEC 105 euros"})
    assert resp.status_code == 200
    assert private_sentinel not in resp.text
    data = resp.json()
    assert data["found"] is True and len(data["sources"]) >= 1
    assert all(s["access"] == "public" for s in data["sources"])
    assert svc.checkpoint_stats() == {"threads": 0, "checkpoints": 0, "writes": 0, "blobs": 0}


# ---------- 8. M1 审查回归：P0 待答问题绑定 + P1 容量满员拒绝与异常路径清理 ----------

def test_p0_consecutive_clarify_requires_current_pending_id_without_consuming_it(monkeypatch):
    """P0 回归：春季追问换秋季追问后，缺 pending_id 或旧按钮均返回 409 且不触发生成、不消耗新追问。"""
    h1 = _hit("cl-002#h1:0", "cl-002", "[Fact Sheet] Spring and autumn start dates differ by school.")
    _patch_chat_env(monkeypatch, [h1])

    llm_prompts: list[str] = []

    def fake_llm(prompt, **kw):
        llm_prompts.append(prompt)
        return {"found": True, "answer": "Autumn starts in September [1].", "sufficiency": "full", "missing": []}

    monkeypatch.setattr(ans_mod, "chat_json", fake_llm)

    def gate_always(q, hits, slots):
        return {
            "slot": "school",
            "question": f"Which school for: {q}",
            "options": [
                {"value": "ITEEM", "label": "ITEEM"},
                {"value": "IG2I", "label": "IG2I"},
                {"value": "all", "label": "全部列出"},
            ],
        }

    svc = ChatService(gate_fn=gate_always)
    monkeypatch.setattr(main, "chat_service", svc)
    client = TestClient(main.app)

    # 第 1 次追问：春季问题
    r_spring = client.post("/chat", json={"message": "春季学期什么时候开学？", "enable_clarify": True}).json()
    sid = r_spring["session_id"]
    pid_spring = r_spring["pending_id"]
    assert r_spring["status"] == "clarify" and pid_spring

    # 换成秋季问题并触发第 2 次追问（旧春季线程应被清理，仅保留秋季暂停线程）
    r_autumn = client.post(
        "/chat",
        json={"message": "秋季学期什么时候开学？", "session_id": sid, "enable_clarify": True},
    ).json()
    pid_autumn = r_autumn["pending_id"]
    assert r_autumn["status"] == "clarify" and r_autumn["cancelled_pending"] is True
    assert pid_autumn and pid_autumn != pid_spring
    assert svc.checkpoint_stats()["threads"] == 1
    assert len(llm_prompts) == 0

    # 1) 缺失 pending_id：返回 409，不触发生成，不消耗秋季待答问题
    assert client.post("/chat", json={"session_id": sid, "clarify_choice": "ITEEM"}).status_code == 409
    assert len(llm_prompts) == 0 and svc.checkpoint_stats()["threads"] == 1

    # 2) 使用旧按钮（pid_spring）：返回 409，不触发生成，不消耗秋季待答问题
    assert client.post(
        "/chat", json={"session_id": sid, "clarify_choice": "ITEEM", "pending_id": pid_spring},
    ).status_code == 409
    assert len(llm_prompts) == 0 and svc.checkpoint_stats()["threads"] == 1

    # 3) 使用当前 pending_id 但传非法选项：返回 400，不消耗秋季待答问题
    assert client.post(
        "/chat", json={"session_id": sid, "clarify_choice": "INVALID_OPT", "pending_id": pid_autumn},
    ).status_code == 400
    assert len(llm_prompts) == 0 and svc.checkpoint_stats()["threads"] == 1

    # 4) 传入正确 pid_autumn 和合法选项：正常 200 恢复秋季问题并清理线程
    r_ok = client.post(
        "/chat", json={"session_id": sid, "clarify_choice": "ITEEM", "pending_id": pid_autumn},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["status"] == "completed" and "秋季" in r_ok.json()["message"]
    assert len(llm_prompts) == 1 and "秋季" in llm_prompts[0]
    assert svc.checkpoint_stats() == {"threads": 0, "checkpoints": 0, "writes": 0, "blobs": 0}


def test_p1_capacity_full_with_busy_session_rejects_new_session(monkeypatch):
    """P1 回归：max_sessions=1 且已有会话忙碌时，拒绝新建第二个会话（不突破容量上限）。"""
    h1 = _hit("cl-001#h1:0", "cl-001", "[Doc › CVEC] CVEC is 105 euros.")
    _patch_chat_env(monkeypatch, [h1])

    entered = threading.Event()
    release = threading.Event()

    def slow_llm(prompt, **kw):
        if "HOLD_SLOT" in prompt:
            entered.set()
            release.wait(timeout=5.0)
        return {"found": True, "answer": "CVEC is 105 euros [1].", "sufficiency": "full", "missing": []}

    monkeypatch.setattr(ans_mod, "chat_json", slow_llm)
    svc = ChatService(max_sessions=1)
    monkeypatch.setattr(main, "chat_service", svc)
    client = TestClient(main.app)

    holder: dict = {}

    def run_s1():
        holder["resp"] = client.post("/chat", json={"message": "HOLD_SLOT"})

    t = threading.Thread(target=run_s1)
    t.start()
    assert entered.wait(timeout=3.0)

    # 会话 1 忙碌且 max_sessions=1：新建会话 2 必须被拒绝（503），且总数不超过 1
    r2 = client.post("/chat", json={"message": "new session while full"})
    assert r2.status_code == 503
    assert svc.store.count() == 1

    release.set()
    t.join(timeout=5.0)
    assert holder["resp"].status_code == 200

    # 会话 1 释放后变为空闲：新建会话 2 正常淘汰会话 1 并成功返回 200
    r3 = client.post("/chat", json={"message": "new session after idle"})
    assert r3.status_code == 200 and svc.store.count() == 1


@pytest.mark.parametrize("trigger_path", ["create", "resume", "delete"])
def test_p1_expired_paused_thread_cleaned_even_when_busy_conflict_raises(monkeypatch, trigger_path):
    """P1 回归：过期暂停会话出表后，即使另一会话并发冲突抛 409，仍须在释放全局锁后清理过期线程。"""
    h1 = _hit("cl-001#h1:0", "cl-001", "[Doc › Calendar] Dates vary by school.")
    _patch_chat_env(monkeypatch, [h1])

    now = [1000.0]
    entered = threading.Event()
    release = threading.Event()

    def slow_llm(prompt, **kw):
        if "HOLD_B" in prompt:
            entered.set()
            release.wait(timeout=5.0)
        return {"found": True, "answer": "Dates [1].", "sufficiency": "full", "missing": []}

    monkeypatch.setattr(ans_mod, "chat_json", slow_llm)

    def gate_pause(q, hits, slots):
        return {
            "slot": "school",
            "question": "Which school?",
            "options": [{"value": "ITEEM", "label": "ITEEM"}, {"value": "all", "label": "全部列出"}],
        }

    svc = ChatService(max_sessions=5, ttl_seconds=60.0, clock=lambda: now[0], gate_fn=gate_pause)
    monkeypatch.setattr(main, "chat_service", svc)
    client = TestClient(main.app)

    # 1. 创建会话 A 并暂停（持有 1 个 InMemorySaver 线程）
    ra = client.post("/chat", json={"message": "Spring?", "enable_clarify": True}).json()
    assert ra["status"] == "clarify"
    sid_a = ra["session_id"]
    thread_a = svc.store.get_snapshot("pub", sid_a).pending.turn_thread_id
    assert thread_a in svc.checkpointer.storage

    # 2. 推进 40s 创建会话 B（B 未过期）
    now[0] += 40.0
    rb = client.post("/chat", json={"message": "Init B"}).json()
    sid_b = rb["session_id"]

    # 3. 先让会话 B 处于在途忙碌状态，再推进 30s（A 已闲置 70s > 60s 过期）并对 B 触发并发 409
    holder: dict = {}

    def hold_b():
        holder["resp"] = client.post("/chat", json={"message": "HOLD_B", "session_id": sid_b})

    t = threading.Thread(target=hold_b)
    t.start()
    try:
        assert entered.wait(timeout=3.0)
        now[0] += 30.0
        assert thread_a in svc.checkpointer.storage

        if trigger_path == "create":
            conflict = client.post("/chat", json={"message": "conflict B", "session_id": sid_b})
        elif trigger_path == "resume":
            conflict = client.post("/chat", json={"session_id": sid_b, "clarify_choice": "ITEEM", "pending_id": "any"})
        else:
            conflict = client.delete("/chat", headers={"X-Chat-Session": sid_b})

        assert conflict.status_code == 409
        # 即使抛了 409，过期会话 A 的暂停线程也已在释放锁后被彻底清理！
        assert thread_a not in svc.checkpointer.storage
        assert svc.store.count() == 1
    finally:
        release.set()
        t.join(timeout=5.0)

    assert holder["resp"].status_code == 200
    assert svc.checkpoint_stats() == {"threads": 0, "checkpoints": 0, "writes": 0, "blobs": 0}


# ---------- 9. 外部模型隔离：模拟调用覆盖改写成功与降级路径 ----------

def test_history_rewrite_mock_success_and_degradation_paths(monkeypatch):
    """不用真实密钥/网络：mock chat_json 分别验证带历史改写成功路径和失败降级路径。"""
    monkeypatch.setattr(settings, "deepseek_api_key", "test-key")
    seen: list[str] = []

    def ok_chat_json(prompt, **kw):
        seen.append(prompt)
        if "ITEEM" in prompt:
            return {
                "standalone": "ITEEM 春季学期什么时候开学？",
                "uses_history": True,
                "queries": [{"fr": "rentrée semestre printemps ITEEM", "en": "ITEEM spring start"}],
            }
        return {
            "standalone": "CROUS 宿舍什么时候开始申请？",
            "uses_history": True,
            "queries": [{"fr": "candidature logement CROUS", "en": "CROUS housing application"}],
        }

    monkeypatch.setattr(rw_mod, "chat_json", ok_chat_json)
    ok = rw_mod.rewrite_with_history("那什么时候开学？", prev_standalone="ITEEM 春季学期什么时候开学？")
    assert ok.uses_history is True and ok.rewrite.source == "llm"
    assert ok.standalone.startswith("ITEEM")
    assert len(seen) == 1

    def fail_chat_json(prompt, **kw):
        raise LLMError("mock: timeout")

    monkeypatch.setattr(rw_mod, "chat_json", fail_chat_json)
    degraded = rw_mod.rewrite_with_history("那什么时候开学？", prev_standalone="ITEEM 春季学期什么时候开学？")
    assert degraded.uses_history is False
    assert degraded.standalone == "那什么时候开学？"
    assert degraded.rewrite.source in ("glossary", "none(llm 失败)")


# ---------- 10. 演示前接口检查：/chat 全路径响应与错误响应 Cache-Control: no-store ----------

def test_chat_and_ask_responses_carry_no_store_cache_control(monkeypatch):
    """覆盖 /chat 正常回答、主动追问、恢复追问、删除会话及 400/405/409/422 错误响应均含 Cache-Control: no-store，
    且单轮 /ask 与流式 /ask/stream 既有缓存保护不退化、原接口状态码与会话隔离保持不变。"""
    h1 = _hit("cl-001#h1:0", "cl-001", "[Doc › CVEC] The CVEC fee is 105 euros.")
    _patch_chat_env(monkeypatch, [h1])
    monkeypatch.setattr(ans_mod, "chat_json", lambda *a, **kw: {
        "found": True, "answer": "The CVEC fee is 105 euros [1].", "sufficiency": "full", "missing": [],
    })

    def gate_school(q, hits, slots):
        if "school" in slots:
            return None
        return {
            "slot": "school",
            "question": "Which school?",
            "options": [
                {"value": "ITEEM", "label": "ITEEM"},
                {"value": "IG2I", "label": "IG2I"},
            ],
        }

    svc = ChatService(gate_fn=gate_school)
    monkeypatch.setattr(main, "chat_service", svc)
    client = TestClient(main.app)

    # 1) 单轮 /ask 与流式 /ask/stream 既有缓存保护不退化
    r_ask = client.get("/ask", params={"q": "CVEC?"})
    assert r_ask.status_code == 200
    assert r_ask.headers.get("cache-control") == "no-store"

    r_stream = client.get("/ask/stream", params={"q": "CVEC?"})
    assert r_stream.status_code == 200
    assert "no-store" in (r_stream.headers.get("cache-control") or "")
    assert "no-cache" in (r_stream.headers.get("cache-control") or "")

    # 2) POST /chat 正常回答（200）
    r_ok = client.post("/chat", json={"message": "CVEC?"})
    assert r_ok.status_code == 200
    assert r_ok.headers.get("cache-control") == "no-store"
    sid = r_ok.json()["session_id"]
    assert r_ok.json()["status"] == "completed" and r_ok.json()["found"] is True

    # 3) POST /chat 主动追问（200）与恢复追问（200）
    r_clarify = client.post("/chat", json={"message": "Spring start?", "enable_clarify": True})
    assert r_clarify.status_code == 200
    assert r_clarify.headers.get("cache-control") == "no-store"
    assert r_clarify.json()["status"] == "clarify"
    sid2, pid2 = r_clarify.json()["session_id"], r_clarify.json()["pending_id"]

    r_resume = client.post("/chat", json={"session_id": sid2, "clarify_choice": "ITEEM", "pending_id": pid2})
    assert r_resume.status_code == 200
    assert r_resume.headers.get("cache-control") == "no-store"
    assert r_resume.json()["status"] == "completed"

    # 4) DELETE /chat 正常删除（200）
    r_del_ok = client.request("DELETE", "/chat", json={"session_id": sid})
    assert r_del_ok.status_code == 200
    assert r_del_ok.headers.get("cache-control") == "no-store"
    assert r_del_ok.json() == {"deleted": True}

    # 5) 错误响应：400（缺令牌 / URL 带令牌 / 缺消息）、405（方法不允许）、409（重复恢复）、422（参数校验失败）
    err_cases = [
        (client.delete("/chat"), 400),
        (client.post("/chat?session_id=tok123", json={"message": "CVEC?"}), 400),
        (client.delete("/chat?session_id=tok123"), 400),
        (client.post("/chat", json={}), 400),
        (client.get("/chat"), 405),
        (client.post("/chat", json={"session_id": sid2, "clarify_choice": "ITEEM", "pending_id": pid2}), 409),
        (client.post("/chat", json={"k": 99}), 422),
    ]
    for resp, expected_code in err_cases:
        assert resp.status_code == expected_code, (resp.request.method, resp.request.url, resp.status_code)
        assert resp.headers.get("cache-control") == "no-store", (expected_code, resp.headers)
