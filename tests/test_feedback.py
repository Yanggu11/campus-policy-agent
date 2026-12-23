"""只用每项测试创建的临时库和合成文本。"""
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app import answer, feedback, llm, main
from app.config import settings
from tests.test_agent_stream import _hit, _parse_sse, _patch_basic_api
from tests.test_versions import test_db  # noqa: F401


@pytest.fixture
def records(test_db, monkeypatch):
    test_db.execute(Path("db/feedback.sql").read_text())
    test_db.commit()
    assert test_db.info.dbname.startswith("campus_test_")
    url = settings.database_url.rsplit("/", 1)[0] + "/" + test_db.info.dbname
    monkeypatch.setattr(settings, "feedback_public_url", url)
    # 故意使用同一个临时库，验证即使运维误配，范围校验仍然生效。
    monkeypatch.setattr(settings, "feedback_private_url", url)
    monkeypatch.setattr(settings, "include_private", False)
    return test_db


def sample():
    return {"message": "问 test@example.org", "engine": "graph", "answer": "答 [1]", "found": True,
            "sources": [{"n": 1, "doc_id": "example", "text": "不存原文", "access": "public"}],
            "session_id": "不存会话", "timing_ms": {"generate": 10},
            "verify": {"tool_calls": [{"tool": "search_more", "status": "ok", "args": "不存参数"}]}}


def test_disabled_rejects_recording_and_unknown_tokens():
    assert feedback.record(sample(), []) == sample()
    client = TestClient(main.app)
    assert client.post("/feedback", json={"feedback_token": str(uuid4()), "vote": 1}).status_code == 404


def test_scope_cleanup_and_votes(records, monkeypatch):
    client = TestClient(main.app)
    q = sample()
    result = feedback.record(q, [{"prompt": 5, "completion": 3, "error": "不存错误"}])
    ref = {"feedback_token": result["feedback_token"]}
    assert feedback.record(q, [])["feedback_token"] != ref["feedback_token"]
    row = records.execute("SELECT question,answer,citations,tools,timing_ms,model_calls FROM qa_record").fetchone()
    assert row == ("问 [已隐藏]", "答 [1]", [{"n": 1, "doc_id": "example"}],
                   [{"tool": "search_more", "status": "ok"}], {"generate": 10}, [{"prompt": 5, "completion": 3}])
    for bad in ({"vote": 0}, {"vote": True}, {"scope": "private", "vote": 1}, {"correction": "  "}, {}):
        assert client.post("/feedback", json=ref | bad).status_code == 422
    for data in ({"vote": 1}, {"vote": 1}, {"vote": -1}, {"correction": "请更正 sk-secret"}):
        assert client.post("/feedback", json=ref | data).status_code == 200
    assert records.execute("SELECT vote,correction FROM qa_record WHERE vote IS NOT NULL").fetchall() == [
        (-1, "请更正 [已隐藏]")]
    q["sources"][0]["access"] = "private"
    assert "feedback_token" not in feedback.record(q, [])
    monkeypatch.setattr(settings, "include_private", True)
    private = {"feedback_token": feedback.record(q, [])["feedback_token"]}
    assert client.post("/feedback", json=ref | {"vote": 1}).status_code == 404
    assert client.request("DELETE", "/feedback", json=ref).status_code == 404
    monkeypatch.setattr(settings, "include_private", False)
    assert client.request("DELETE", "/feedback", json=private).status_code == 404
    assert client.request("DELETE", "/feedback", json=ref).status_code == 200
    assert client.post("/feedback", json=ref | {"vote": 1}).status_code == 404
    assert records.execute("SELECT scope,vote FROM qa_record ORDER BY scope").fetchall() == [
        ("private", None), ("public", None)]


def test_api_sync_stream_and_chat(records, monkeypatch):
    _patch_basic_api(monkeypatch, [_hit("a:1", "a", "The fee is 105 euros.")])

    def reply(*args, **kwargs):
        llm._record({"role": "answer", "prompt": 5, "completion": 3})
        return {"found": True, "answer": "105 euros [1].", "sufficiency": "full", "missing": []}

    monkeypatch.setattr(answer, "chat_json", reply)
    client = TestClient(main.app)
    first = client.get("/ask", params={"q": "CVEC?"})
    assert first.headers["cache-control"] == "no-store"
    stream = client.get("/ask/stream", params={"q": "CVEC?"})
    chat = client.post("/chat", json={"message": "What is the CVEC fee?"})
    responses = [first.json(), _parse_sse(stream.text)[-1][1], chat.json()]
    assert len({r["feedback_token"] for r in responses}) == 3
    rows = records.execute("SELECT citations,model_calls FROM qa_record").fetchall()
    assert len(rows) == 3
    assert all(refs[0]["doc_id"] == "a" and calls[0]["prompt"] == 5 for refs, calls in rows)
