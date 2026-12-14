"""共用问答入口（app/agent/run.py）：/ask 和评测传进来的配置原样交给检索、补检索和 Verifier。"""
from datetime import date

import app.agent.run as run
from app.answer import Answer
from app.config import settings
from app.retrieval.pipeline import Result
from app.retrieval.rewrite import Rewrite


def test_options_default_to_settings_and_none_means_settings(monkeypatch):
    monkeypatch.setattr(settings, "answer_k", 6)
    monkeypatch.setattr(settings, "verify_retry", "all")
    monkeypatch.setattr(settings, "version_rules", False)
    monkeypatch.setattr(settings, "include_private", False)
    o = run.AskOptions.from_settings(retry=None, versions=None, v1=None)
    assert (o.k, o.retry, o.versions, o.v1, o.include_private, o.has_vectors, o.engine) == (
        6, "all", False, True, False, True, "graph"
    )
    o = run.AskOptions.from_settings(k=3, retry="none", versions=True, v23=False, include_private=True,
                                     has_vectors=False, mode="bm25", dedupe=False, as_of=date(2025, 10, 1))
    assert (o.k, o.retry, o.versions, o.v23, o.include_private, o.has_vectors, o.mode, o.dedupe, o.as_of) == \
           (3, "none", True, False, True, False, "bm25", False, date(2025, 10, 1))


def test_answer_question_passes_options_through(monkeypatch):
    seen = {}
    first = ["h1", "h2"]
    rw = Rewrite("q", ["q", "q fr"], "llm")

    def fake_retrieve(conn, index, emb, model, q, k, mode, use_rewrite, include_private, has_vectors, **kw):
        seen["retrieve"] = (q, k, mode, use_rewrite, include_private, has_vectors, kw)
        return Result(first, "hybrid", rw)

    def fake_more(conn, index, emb, model, q, rewrite, queries, include_private, has_vectors, **kw):
        seen["more"] = (q, rewrite, queries, include_private, has_vectors, kw)
        return ["h9"]

    def fake_verified(q, hits, more, **kw):
        seen["verified"] = (q, hits, kw)
        assert more(["缺口"], 4) == ["h9"]
        return Answer(text="a", found=True)

    monkeypatch.setattr(run, "retrieve", fake_retrieve)
    monkeypatch.setattr(run, "retrieve_more", fake_more)
    monkeypatch.setattr(run, "answer_verified", fake_verified)
    opts = run.AskOptions(k=6, include_private=True, has_vectors=True, versions=True, as_of=date(2026, 3, 1),
                          v1=True, v23=False, retry="key", short_retry=False, dedupe=False, engine="legacy")
    r = run.answer_question("conn", "idx", "emb", "m", "q", opts, rw=rw)
    assert seen["retrieve"] == ("q", 6, "hybrid", True, True, True,
                                {"rw": rw, "dedupe": False, "versions": True, "as_of": date(2026, 3, 1)})
    assert seen["more"] == ("q", rw, ["缺口"], True, True,
                            {"exclude": first, "limit": 4, "versions": True, "as_of": date(2026, 3, 1)})
    assert seen["verified"] == ("q", first, {"v1": True, "v23": False, "retry": "key", "short_retry": False})
    assert r.hits == first and r.rewrite is rw and r.answer.text == "a" and set(r.timing) == {"retrieve", "generate"}


def test_ask_without_rewrite_lets_retrieve_rewrite_live(monkeypatch):
    """/ask 不传 rw：检索里现场改写（和原来一样），返回的 rewrite 是检索实际用的那份。"""
    rw = Rewrite("q", ["q"], "glossary")
    monkeypatch.setattr(run, "retrieve", lambda *a, **kw: (kw["rw"] is None or (_ for _ in ()).throw(AssertionError()))
                        and Result([], "bm25", rw))
    monkeypatch.setattr(run, "answer_verified", lambda q, hits, more, **kw: Answer(text="", found=False))
    r = run.answer_question("c", "i", "e", "m", "q",
                            run.AskOptions(k=6, include_private=False, has_vectors=False, engine="legacy"))
    assert r.rewrite is rw and r.mode == "bm25"
