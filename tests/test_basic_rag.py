from io import StringIO
from types import SimpleNamespace

import pytest

from evals import basic_rag as rag


def test_direct_chain_uses_only_public_inputs(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    calls = []
    monkeypatch.setattr(rag, "generate", lambda q, hits: calls.append((q, hits)))
    chain = rag.basic_chain(lambda q: SimpleNamespace(question=q, hits=[SimpleNamespace(access=q)]))
    chain.invoke("public")
    with pytest.raises(ValueError):
        chain.invoke("private")
    assert [q for q, _ in calls] == ["public"]
    assert rag.os.environ["LANGSMITH_TRACING"] == "false"


def test_budget_stops_before_extra_requests():
    requests = []
    data = {"usage": {"prompt_tokens": 100, "completion_tokens": 20},
            "model": rag.MODEL, "choices": [{"finish_reason": "stop"}]}

    def post(*args, **kw):
        requests.append(kw)
        return SimpleNamespace(json=lambda: data, raise_for_status=lambda: None)

    guard = rag.Budget(post, StringIO())
    url = rag.URL + "/chat/completions"
    body = dict(model=rag.MODEL, max_tokens=3000, enable_thinking=False)
    guard(url, json=body)
    assert guard.spent == 180
    for attr, value in (("calls", 48), ("spent", 456001)):
        setattr(guard, attr, value)
        with pytest.raises(RuntimeError):
            guard(url, json=body)
        setattr(guard, attr, 0)
    with pytest.raises(RuntimeError):
        guard("https://invalid.example", json=body)
    assert len(requests) == 1
    data["usage"] = {}
    with pytest.raises(RuntimeError, match="用量未知"):
        guard(url, json=body)
