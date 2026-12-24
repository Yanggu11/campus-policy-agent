"""检索流程：查询改写 → 每种说法分别跑 BM25 / 向量 → RRF 合并 → 回库取原文 → 去重。

接口（app/main.py）和评测脚本共用这一段，保证两边结果一致。
"""
from dataclasses import dataclass
from datetime import date
from typing import Callable, Literal

import psycopg

from app.campuses import question_campus, strip_campus_terms
from app.retrieval.bm25 import BM25Index
from app.retrieval.diversify import diversify
from app.retrieval.embed import Embedder
from app.retrieval.hits import Hit, fetch_hits
from app.retrieval.hybrid import weighted_rrf
from app.retrieval.rewrite import Rewrite, rewrite
from app.retrieval.vector import vector_search, vector_search_tables
from app.retrieval.versioning import apply_versions

Mode = Literal["hybrid", "bm25", "vector"]

# 表格候选补充分支参数（经多轮与普通开发集消融验证，仅在原查询表格向量足够接近全局最优时触发）
TABLE_BRANCH_K = 12
TABLE_REL_MARGIN = 0.02
TABLE_BRANCH_WEIGHT = 1.2


@dataclass
class Result:
    hits: list[Hit]
    mode: Mode
    rewrite: Rewrite


def retrieve(conn: psycopg.Connection, index: BM25Index, get_embedder: Callable[[], Embedder], model: str,
             q: str, k: int, mode: Mode, use_rewrite: bool, include_private: bool,
             has_vectors: bool, rw: Rewrite | None = None, dedupe: bool = True,
             versions: bool = False, as_of: date | None = None, campus: str | None = None) -> Result:
    """rw：评测时传入存盘的改写结果，保证重复跑结果一致（大模型改写不稳定，见决策 004）。

    versions：版本规则（docs/version-chain.md 第 8 节）。去重后按 as_of（默认今天）和问题里的学年标注版本状态，
    把同族里更合适的版本补进来、和新版几乎相同的旧版段落并掉，再截到 k 条（并掉的位置由后面的结果补上）。

    dedupe=False 只给消融实验用（evals/ablation.py）：不合并同节、翻译和同文档结果，直接取前 k 条。
    """
    if mode != "bm25" and not has_vectors:
        mode = "bm25"                                     # 还没生成向量时退回 BM25，返回里如实写明
    if campus is None:
        campus = question_campus(q)
    if rw is None:
        rw = rewrite(q, private=include_private) if use_rewrite else Rewrite(q)
    n = max(30, k * 6)                                    # 多取候选，去重会合并掉一部分
    bm25_lists: list[list[tuple[str, float]]] = []
    if mode in ("bm25", "hybrid"):
        bm25_queries = [strip_campus_terms(x) for x in rw.queries] if campus else rw.queries
        bm25_lists = [index.search(x, n) for x in bm25_queries]
    vecs: list[list[float]] = []
    vec_lists: list[list[tuple[str, float]]] = []
    if mode in ("vector", "hybrid"):
        vecs = get_embedder().encode(rw.queries)          # 一次批量编码所有说法
        vec_lists = [vector_search(conn, v, model, n, include_private) for v in vecs]

    weighted_lists: list[tuple[float, list[tuple[str, float]]]] = []
    for i in range(len(rw.queries)):
        bl = bm25_lists[i] if bm25_lists else []
        vl = vec_lists[i] if vec_lists else []
        if bl:
            weighted_lists.append((1.0, bl))
        if vl:
            # 原查询（如中文）在英法语料上 BM25 零命中时补齐跨语言向量权重，避免被多条改写双通道淹没
            w = 2.0 if (mode == "hybrid" and i == 0 and not bl) else 1.0
            weighted_lists.append((w, vl))

    # 相对余量表格分支：仅当原查询的表格向量接近全局最高相似度（差距 <= TABLE_REL_MARGIN）时加入融合
    if mode in ("vector", "hybrid") and vecs and vec_lists and vec_lists[0]:
        top1_sim = vec_lists[0][0][1]
        tbl = [
            (cid, sim)
            for cid, sim in vector_search_tables(conn, vecs[0], model, TABLE_BRANCH_K, include_private)
            if sim >= top1_sim - TABLE_REL_MARGIN
        ]
        if tbl:
            weighted_lists.append((TABLE_BRANCH_WEIGHT, tbl))

    ranked = weighted_rrf(weighted_lists) if len(weighted_lists) > 1 else (
        weighted_lists[0][1] if weighted_lists else []
    )
    hits = fetch_hits(conn, ranked, include_private, campus=campus)
    # 仅对校区明确匹配的短通知放宽每份文档的段落数，保留跨章节步骤。
    short_docs: set[str] = set()
    if campus and dedupe:
        scoped = {h.doc_id for h in hits if campus in h.scope.get("campus", [])}
        if scoped:
            short_docs = {row[0] for row in conn.execute(
                "SELECT s.doc_id FROM chunk c JOIN section s ON s.section_id = c.section_id "
                "WHERE s.doc_id = ANY(%s) GROUP BY s.doc_id HAVING count(*) <= 8",
                (sorted(scoped),),
            )}
    use_versions = versions and dedupe and mode != "bm25"  # 补同族版本要用向量找对应段落
    if dedupe:
        hits = diversify(hits, k + (4 if use_versions else 0),
                         per_doc=lambda doc: 4 if doc in short_docs else 2)
    if use_versions:
        hits = apply_versions(conn, hits, q, as_of or date.today(), model, include_private, campus=campus)
    hits = hits[:k]
    return Result(hits, mode, rw)


def _same(a: Hit, b: Hit) -> bool:
    """两条结果是否重复：块有重叠，或是同一条出处（去重合并后同一节的块可能不同）。"""
    return bool(set(a.chunk_ids) & set(b.chunk_ids)) or a.citation == b.citation


def retrieve_more(conn: psycopg.Connection, index: BM25Index, get_embedder: Callable[[], Embedder], model: str,
                  q: str, rw: Rewrite, extra_queries: list[str], include_private: bool, has_vectors: bool,
                  exclude: list[Hit], limit: int, pool: int = 12, per_query: int = 3,
                  versions: bool = False, as_of: date | None = None) -> list[Hit]:
    """Verifier 补检索（docs/verifier-design.md 第 3、4 节）：第一轮没找全时再取一些新结果。

    = 原查询的前 pool 条里第一轮没给过的（先放）+ 每条 extra_queries（模型写的缺口检索词）单独检索的前 per_query 条，
    去掉和 exclude（要保留的第一轮结果）及彼此重复的，最多 limit 条。

    原查询为什么要重新检索一次、而不是第一轮直接取 12 条：12-12 在开发集上试过，候选从 36 加到 72 后
    RRF 合并的分数变了，公开索引 55 题里 32 题、全量索引 60 题里 42 题的前 6 条跟着变。第一轮保持不动，
    补检索只在 1–2 成的题上发生，多一次检索（几百毫秒）可以接受。
    """
    campus = question_campus(q)
    first = retrieve(conn, index, get_embedder, model, q, pool, "hybrid", True, include_private, has_vectors,
                     rw=rw, versions=versions, as_of=as_of, campus=campus).hits
    picked: list[Hit] = []

    def add(h: Hit) -> None:
        if len(picked) < limit and not any(_same(h, x) for x in [*exclude, *picked]):
            picked.append(h)

    # 原查询第 7–12 名排在前面，缺口检索词的结果补在后面。12-12 试跑：反过来排时两个检索词各 3 条就占掉 6 个位置，
    # dev-020 排第 11 名的证据又被挤掉
    for h in first:
        add(h)
    for eq in extra_queries:
        for h in retrieve(conn, index, get_embedder, model, eq, per_query, "hybrid", False, include_private,
                          has_vectors, rw=Rewrite(eq), versions=versions, as_of=as_of, campus=campus).hits:
            add(h)
    return picked
