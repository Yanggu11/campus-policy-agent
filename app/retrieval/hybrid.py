"""混合检索：用 RRF（倒数排名融合）合并 BM25 和向量检索的结果。

RRF(d) = Σ 1 / (k + 名次)，k 通常取 60。只看名次、不看原始分数，
所以不用管 BM25 分数（几到几十）和余弦相似度（0 到 1）量纲不同，也不用调权重。
（文枢实验 A5 的教训：融合一个弱检索器没有增益，所以向量模型必须是真正懂语义的。）
"""

RRF_K = 60


def rrf(*ranked_lists: list[tuple[str, float]], k: int = RRF_K) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, (cid, _) in enumerate(ranked, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)
