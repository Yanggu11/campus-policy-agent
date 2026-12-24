from app.ingest.chunker import chunk_section
from app.ingest.models import Section
from app.ingest.privacy import scrub


def test_personal_email_masked_institutional_kept():
    out = scrub("Contact : jean.dupont@gmail.com ou scolarite.ecole@centralelille.fr")
    assert "gmail" not in out
    assert "scolarite.ecole@centralelille.fr" in out


def test_phone_numbers_not_touched():
    # 校园紧急电话必须保留：电话号码不做自动屏蔽
    assert scrub("En cas d'urgence : 06 08 00 00 00") == "En cas d'urgence : 06 08 00 00 00"


def test_chunks_are_scrubbed():
    sec = Section("cl-x#a", "cl-x", None, 1, "heading", "Contacts", ["Doc", "Contacts"],
                  text=["Écrire à prof.perso@hotmail.fr pour les questions."])
    assert "hotmail" not in chunk_section(sec, "fr")[0].text


def test_retrieve_passes_private_flag_and_blocks_disallowed_provider_before_http(monkeypatch):
    """P0-3：retrieve() 调用 rewrite() 必须传递 private=include_private，
    在供应商 private_ok=False 时于 HTTP 请求前拦截，公开模式与预设 Rewrite 均保持正常。"""
    import httpx
    from app import llm
    from app.config import settings
    from app.retrieval import pipeline, rewrite as rw

    monkeypatch.setattr(settings, "deepseek_api_key", "x")
    monkeypatch.setitem(llm.PROVIDERS, "deepseek", llm.PROVIDERS["deepseek"] | {"private_ok": False})
    http_calls = []

    def fake_post(url, **kw):
        http_calls.append((url, kw))
        return httpx.Response(
            200,
            json={"model": "deepseek-flash", "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                  "choices": [{"finish_reason": "stop",
                               "message": {"content": '{"queries": [{"fr": "rattrapage", "en": "retake"}]}'}}]},
            request=httpx.Request("POST", url),
        )

    class DummyIdx:
        def search(self, q, n):
            return []

    monkeypatch.setattr(llm.httpx, "post", fake_post)
    monkeypatch.setattr(pipeline, "fetch_hits", lambda *a, **kw: [])
    rw.llm_variants.cache_clear()
    try:
        # 1) 私有模式：被 check_private 拦在 HTTP 请求之前（0 次外发），走安全兜底
        res_priv = pipeline.retrieve(
            conn=None, index=DummyIdx(), get_embedder=lambda: None, model="m",  # type: ignore[arg-type]
            q="内部补考规则", k=5, mode="bm25", use_rewrite=True,
            include_private=True, has_vectors=False,
        )
        assert http_calls == []
        assert res_priv.rewrite.source != "llm"

        # 2) 公开模式：正常工作，正常发起改写请求
        res_pub = pipeline.retrieve(
            conn=None, index=DummyIdx(), get_embedder=lambda: None, model="m",  # type: ignore[arg-type]
            q="公开补考规则", k=5, mode="bm25", use_rewrite=True,
            include_private=False, has_vectors=False,
        )
        assert len(http_calls) == 1
        assert res_pub.rewrite.source == "llm"

        # 3) 预先提供 Rewrite：不重复调用模型
        preset = rw.Rewrite("预设问题", ["rattrapage"], "llm")
        res_preset = pipeline.retrieve(
            conn=None, index=DummyIdx(), get_embedder=lambda: None, model="m",  # type: ignore[arg-type]
            q="预设问题", k=5, mode="bm25", use_rewrite=True,
            include_private=True, has_vectors=False, rw=preset,
        )
        assert len(http_calls) == 1
        assert res_preset.rewrite is preset
    finally:
        rw.llm_variants.cache_clear()


def test_sample_test_draft_one_passes_private_flag(monkeypatch):
    """同类入口核查：evals.sample_test.draft_one 必须根据章节权限传递 private 标记。"""
    import httpx
    import pytest
    from app import llm
    from app.config import settings
    from evals import sample_test as st

    monkeypatch.setattr(settings, "deepseek_api_key", "x")
    monkeypatch.setitem(llm.PROVIDERS, "deepseek", llm.PROVIDERS["deepseek"] | {"private_ok": False})
    http_calls = []

    def fake_post(url, **kw):
        http_calls.append(url)
        return httpx.Response(
            200,
            json={"model": "deepseek-flash", "usage": {},
                  "choices": [{"finish_reason": "stop", "message": {"content": '{"suitable": false}'}}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(llm.httpx, "post", fake_post)
    sec_priv = st.Section("cl-999", "cl-999#s1", "private", "fr", "Internal", "Sec", "Contenu interne", 1)
    sec_pub = st.Section("cl-001", "cl-001#s1", "public", "fr", "Public", "Sec", "Contenu public", 1)

    with pytest.raises(llm.LLMConfigError, match="非公开"):
        st.draft_one({"type": "fact", "access": "private", "lang": "zh"}, sec_priv, [])
    assert http_calls == []

    # 公开 slot 但邻居含非公开章节也应拦截
    with pytest.raises(llm.LLMConfigError, match="非公开"):
        st.draft_one({"type": "multi_hop", "access": "public", "lang": "zh"}, sec_pub, [sec_priv])
    assert http_calls == []

    # 纯公开章节允许正常发送
    out = st.draft_one({"type": "fact", "access": "public", "lang": "zh"}, sec_pub, [])
    assert out == {"suitable": False} and len(http_calls) == 1
