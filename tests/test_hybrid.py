from app.retrieval.embed import to_pgvector
from app.retrieval.hybrid import rrf


def test_rrf_rewards_items_found_by_both():
    bm25 = [("a", 12.0), ("b", 9.0), ("c", 3.0)]
    vec = [("c", 0.91), ("a", 0.88), ("d", 0.70)]
    fused = [cid for cid, _ in rrf(bm25, vec)]
    assert fused[0] == "a"                       # 两边都排得靠前
    assert fused.index("c") < fused.index("b")   # c 两边都有，b 只在一边
    assert set(fused) == {"a", "b", "c", "d"}


def test_rrf_ignores_raw_score_scale():
    # 原始分数量纲不同（BM25 几十、余弦 0–1）不影响结果，只看名次
    assert rrf([("x", 1000.0), ("y", 1.0)]) == rrf([("x", 0.2), ("y", 0.1)])


def test_single_list_keeps_order():
    assert [c for c, _ in rrf([("a", 1), ("b", 0.5)])] == ["a", "b"]


def test_pgvector_text_format():
    assert to_pgvector([0.1, -0.25]) == "[0.100000,-0.250000]"
