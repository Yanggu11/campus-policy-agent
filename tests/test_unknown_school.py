from datetime import date
from itertools import permutations

import pytest
from fastapi.testclient import TestClient

from app import main
from app.agent.ambiguity import evaluate_gate, parse_table_row
from app.agent.chat import ChatService
from tests.test_chat_m1 import _hit, _patch_chat_env


def parse(text):
    return parse_table_row(text, doc_id="demo", section_id="table", chunk_id="row", seq=1)


@pytest.mark.parametrize("schools", [("ENSCL", "ITEEM", "Nova Sud"), ("Orion", "北院", "Atlas")])
def test_preserve_columns_in_any_order(schools):
    expected = dict(zip(schools, ("08:15", "09:45", "10:30")))
    for order in permutations(schools):
        text = "列1: Start of the semester | " + " | ".join(f"{s}: {expected[s]}" for s in order)
        row = parse(text)
        assert row.cells == expected
        assert row.unmapped == tuple(s for s in order if s not in ("ENSCL", "ITEEM"))


def test_known_school_still_usable_and_unrelated_table_ignored():
    text = "列1: Start of the semester | ENSCL: Feb 1 | Nova Sud: Feb 2 | ITEEM: Feb 3"
    hit = _hit("a:1", "a", text)
    gate = evaluate_gate(None, [hit], standalone="When does the semester start?", lang="en",
                         slots_used={"school": {"value": "ENSCL"}}, as_of=date(2026, 12, 11),
                         include_private=False)
    assert not gate.clarify_payload and "ENSCL" in " ".join(gate.extra_notes)
    assert parse("Inventory | Width: 20 | Height: 40") is None


@pytest.mark.parametrize("labels", ["ENSCL: A | ITEEM: B | Nova: C", "Nova: A | South: B | East: C"])
def test_unknown_school_explicit_in_chat(monkeypatch, labels):
    monkeypatch.setattr("app.answer.chat_json", lambda *a, **kw: pytest.fail("不应调用生成模型"))
    _patch_chat_env(monkeypatch, [_hit("a:1", "a", "列1: Start of the semester | " + labels)])
    monkeypatch.setattr(main, "chat_service", ChatService())
    response = TestClient(main.app).post("/chat", json={
        "message": "When does the semester start?", "as_of": "2026-12-11", "enable_clarify": True})
    assert response.status_code == 200
    data = response.json()
    assert data["found"] is False and "Nova" in data["answer"]
    assert data["boundary_note"] == "unmapped_school_columns"
    assert data["calls"]["generate"] == 0
