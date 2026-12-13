"""查询改写的测试：不联网，大模型调用用假函数替换。"""
from app.config import settings
from app.llm import LLMError
from app.retrieval import rewrite as rw
from app.retrieval.bm25 import BM25Index


def test_glossary_maps_synonyms_to_document_terms():
    # 补考 / 重考 / 挂科 不管用哪个说法，都扩展成文档里实际用的 rattrapage
    for q in ["补考怎么申请", "重考什么时候", "挂科了怎么办"]:
        assert "rattrapage" in rw.glossary_variants(q)[0]


def test_no_glossary_match_means_no_variants():
    assert rw.glossary_variants("hello") == []


def test_original_query_always_kept(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "")
    r = rw.rewrite("补考怎么申请")
    assert r.queries[0] == "补考怎么申请" and r.source == "glossary"


def test_longer_term_wins_over_contained_one():
    # "双学位"里的"学位"不该再触发"毕业与学位"（diplomation 会把检索带到毕业规定上）
    concepts = [e["concept"] for e in rw.matched_entries("想申请硕士双学位")]
    assert concepts == ["双学位"]
    assert "毕业与学位" in [e["concept"] for e in rw.matched_entries("双学位的学位证怎么发")]


def test_llm_gets_only_matched_glossary_entries():
    hint = rw.glossary_hint("挂科了还能再考吗")
    assert "rattrapage" in hint and "logement" not in hint
    assert "logement" in rw.glossary_hint("make-up exam")      # 没命中时给整张表


def test_llm_used_even_when_glossary_hits(monkeypatch):
    # 术语表命中也调大模型：只用表里的关键词会丢掉问题里的其他内容（除颤器、担保人）
    monkeypatch.setattr(settings, "deepseek_api_key", "x")
    monkeypatch.setattr(rw, "llm_variants", lambda q, private=False: ("défibrillateur résidence Léonard de Vinci",
                                                       "defibrillator Léonard de Vinci residence"))
    r = rw.rewrite("Léonard de Vinci 宿舍有除颤器吗？")
    assert r.source == "llm" and "défibrillateur" in r.variants[0]


def test_llm_output_split_into_subqueries(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "x")
    rw.llm_variants.cache_clear()
    monkeypatch.setattr(rw, "chat_json", lambda *a, **k: {"queries": [
        {"fr": "plateforme logement", "en": "housing platform"},
        {"fr": "garant", "en": "guarantor"},
        {"fr": "a", "en": "b"}, {"fr": "c", "en": "d"}]})
    try:
        assert rw.llm_variants("租房平台？担保人？") == ("plateforme logement", "housing platform",
                                                    "garant", "guarantor", "a", "b")   # 最多 3 条子查询
    finally:
        rw.llm_variants.cache_clear()


def test_llm_bad_shape_is_a_failure(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "x")
    rw.llm_variants.cache_clear()
    monkeypatch.setattr(rw, "chat_json", lambda *a, **k: {"fr": "x", "en": "y"})
    try:
        r = rw.rewrite("补考怎么申请")
        assert r.source == "glossary"                     # 格式不对按失败处理，退回术语表
    finally:
        rw.llm_variants.cache_clear()


def test_llm_output_deduplicated(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "x")
    monkeypatch.setattr(rw, "llm_variants", lambda q, private=False: ("examen de rattrapage", "examen de rattrapage", "make-up exam"))
    r = rw.rewrite("make-up exam")
    assert r.source == "llm"
    assert r.variants == ["examen de rattrapage"]          # 重复的、和原句相同的都去掉


def test_llm_failure_falls_back_to_glossary_then_original(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "x")

    def boom(q, private=False):
        raise LLMError("timeout")
    monkeypatch.setattr(rw, "llm_variants", boom)
    r = rw.rewrite("挂科了怎么办")
    assert r.source == "glossary" and "rattrapage" in r.variants[0]
    r = rw.rewrite("make-up exam")
    assert r.queries == ["make-up exam"] and r.source.startswith("none")


def test_rewrite_rescues_chinese_query_for_bm25():
    # 纯中文问题 BM25 命不中法语原文；加上术语表扩展的法语词后能命中
    # 语料至少要几段：只有 2 段时，一个词出现在一半文档里，IDF 正好是 0
    idx = BM25Index(["a", "b", "c", "d"],
                    ["[Rattrapages] L'élève passe une épreuve de rattrapage.", "[Logement] Résidences CROUS.",
                     "[CVEC] La CVEC coûte 105 euros.", "[Stage] La convention de stage est obligatoire."],
                    ["fr"] * 4)
    assert idx.search("补考", 3) == []
    assert idx.search(rw.glossary_variants("补考")[0], 3)[0][0] == "a"


def test_every_glossary_entry_has_terms():
    for e in rw.GLOSSARY:
        assert e["zh"] and e["fr"] and e["en"], e["concept"]
