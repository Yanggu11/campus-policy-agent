from app.retrieval.bm25 import BM25Index
from app.retrieval.hits import Hit

CORPUS = {
    "a": ("[Titre 3 › Rattrapages] En cas de non-validation, l'élève passe une épreuve de rattrapage.", "fr"),
    "b": ("[Titre 3 › Assiduité] Toute absence doit être justifiée dans les deux jours.", "fr"),
    "c": ("[La CVEC] The CVEC is a mandatory contribution of €105 collected by CROUS.", "en"),
    "d": ("[Housing] Students can apply for CROUS residences online.", "en"),
}


def index() -> BM25Index:
    ids = list(CORPUS)
    return BM25Index(ids, [CORPUS[i][0] for i in ids], [CORPUS[i][1] for i in ids])


def test_keyword_ranks_right_chunk_first():
    assert index().search("rattrapages", k=3)[0][0] == "a"
    assert index().search("absence justifiée", k=3)[0][0] == "b"


def test_chinese_query_with_latin_keyword_still_hits():
    # 中文问题里夹着 CVEC 这种专有名词，BM25 仍能命中；纯中文问法语原文则命不中（要靠翻译或向量）
    assert index().search("CVEC 要交多少钱", k=1)[0][0] == "c"
    assert index().search("补考怎么申请", k=3) == []


def test_no_match_returns_nothing():
    assert index().search("zzzz", k=3) == []


def test_empty_index_is_safe():
    assert BM25Index([], [], []).search("x") == []


def test_citation_format():
    h = Hit("cl-112#t3/r:0", 3.2, "...", "fr", "cl-112", "Règlement des études",
            ["Règlement des études", "Titre 3", "Rattrapages"], 9, "v0.2", "2026-07-03",
            "active", "private", "ENT")
    assert h.citation == "[cl-112 · Règlement des études · Titre 3 › Rattrapages · p.9 · v0.2 （2026-07-03）]"
