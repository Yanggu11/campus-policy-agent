"""混合检索：用 RRF（倒数排名融合）合并 BM25 和向量检索的结果。

RRF(d) = Σ w / (k + 名次)，k 通常取 60。只看名次、不看原始分数，
所以不用管 BM25 分数（几到几十）和余弦相似度（0 到 1）量纲不同。
（文枢实验 A5 的教训：融合一个弱检索器没有增益，所以向量模型必须是真正懂语义的。）
"""
from __future__ import annotations

RRF_K = 60


def weighted_rrf(
    weighted_lists: list[tuple[float, list[tuple[str, float]]]],
    k: int = RRF_K,
) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for weight, ranked in weighted_lists:
        if weight <= 0 or not ranked:
            continue
        for rank, (cid, _) in enumerate(ranked, start=1):
            scores[cid] = scores.get(cid, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def rrf(*ranked_lists: list[tuple[str, float]], k: int = RRF_K) -> list[tuple[str, float]]:
    return weighted_rrf([(1.0, ranked) for ranked in ranked_lists], k=k)
