"""查询改写的测试：不联网，大模型调用用假函数替换。"""
import httpx

from app.config import settings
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


def test_llm_variants_used_and_deduplicated(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "x")
    monkeypatch.setattr(rw, "llm_variants", lambda q: ("rattrapage demande", "rattrapage demande", "resit exam"))
    r = rw.rewrite("补考怎么申请")
    assert r.source == "llm+glossary"
    assert r.variants.count("rattrapage demande") == 1 and "resit exam" in r.variants


def test_llm_failure_falls_back_to_glossary(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "x")

    def boom(q):
        raise httpx.ConnectTimeout("timeout")
    monkeypatch.setattr(rw, "llm_variants", boom)
    r = rw.rewrite("补考怎么申请")
    assert r.source.startswith("glossary") and any("rattrapage" in v for v in r.variants)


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
