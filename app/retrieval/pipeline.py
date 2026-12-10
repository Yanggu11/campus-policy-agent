"""检索流程：查询改写 → 每种说法分别跑 BM25 / 向量 → RRF 合并 → 回库取原文 → 去重。

接口（app/main.py）和评测脚本共用这一段，保证两边结果一致。
"""
from dataclasses import dataclass
from typing import Callable, Literal

import psycopg

from app.retrieval.bm25 import BM25Index
from app.retrieval.diversify import diversify
from app.retrieval.embed import Embedder
from app.retrieval.hits import Hit, fetch_hits
from app.retrieval.hybrid import rrf
from app.retrieval.rewrite import Rewrite, rewrite
from app.retrieval.vector import vector_search

Mode = Literal["hybrid", "bm25", "vector"]


@dataclass
class Result:
    hits: list[Hit]
    mode: Mode
    rewrite: Rewrite


def retrieve(conn: psycopg.Connection, index: BM25Index, get_embedder: Callable[[], Embedder], model: str,
             q: str, k: int, mode: Mode, use_rewrite: bool, include_private: bool,
             has_vectors: bool, rw: Rewrite | None = None, dedupe: bool = True) -> Result:
    """rw：评测时传入存盘的改写结果，保证重复跑结果一致（大模型改写不稳定，见决策 004）。

    dedupe=False 只给消融实验用（evals/ablation.py）：不合并同节、翻译和同文档结果，直接取前 k 条。
    """
    if mode != "bm25" and not has_vectors:
        mode = "bm25"                                     # 还没生成向量时退回 BM25，返回里如实写明
    if rw is None:
        rw = rewrite(q) if use_rewrite else Rewrite(q)
    n = max(30, k * 6)                                    # 多取候选，去重会合并掉一部分
    lists: list[list[tuple[str, float]]] = []
    if mode in ("bm25", "hybrid"):
        lists += [r for r in (index.search(x, n) for x in rw.queries) if r]   # 全是生词的说法直接跳过
    if mode in ("vector", "hybrid"):
        vecs = get_embedder().encode(rw.queries)          # 一次批量编码所有说法
        lists += [vector_search(conn, v, model, n, include_private) for v in vecs]
    ranked = rrf(*lists) if len(lists) > 1 else (lists[0] if lists else [])
    hits = fetch_hits(conn, ranked, include_private)
    return Result(diversify(hits, k) if dedupe else hits[:k], mode, rw)
