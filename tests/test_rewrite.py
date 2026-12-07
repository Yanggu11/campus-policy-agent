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


def test_glossary_hit_skips_llm(monkeypatch):
    # 术语表命中时不调大模型：消融里大模型的长句反而把排序带偏，还多 1.5 秒
    monkeypatch.setattr(settings, "deepseek_api_key", "x")

    def should_not_call(q):
        raise AssertionError("命中术语表时不应调用大模型")
    monkeypatch.setattr(rw, "llm_variants", should_not_call)
    r = rw.rewrite("挂科了还能再考吗")
    assert r.source == "glossary" and any("rattrapage" in v for v in r.variants)


def test_llm_used_when_glossary_misses_and_deduplicated(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "x")
    monkeypatch.setattr(rw, "llm_variants", lambda q: ("examen de rattrapage", "examen de rattrapage", "make-up exam"))
    r = rw.rewrite("make-up exam")
    assert r.source == "llm"
    assert r.variants == ["examen de rattrapage"]          # 重复的、和原句相同的都去掉


def test_llm_failure_falls_back_to_original_only(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "x")

    def boom(q):
        raise LLMError("timeout")
    monkeypatch.setattr(rw, "llm_variants", boom)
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
