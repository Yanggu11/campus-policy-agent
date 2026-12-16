"""表格检索表示、选择性刷新与回滚、加权 RRF 与相对余量表格分支的回归测试。"""
from __future__ import annotations

from datetime import date
import hashlib
import json
from pathlib import Path

import pytest

from app.config import settings
from app.ingest.manifest import DocRecord
from app.ingest.models import Chunk, Section
from app.ingest.store import write_document
from app.retrieval.bm25 import build_index
from app.retrieval.embed import to_pgvector
from app.retrieval.hybrid import rrf, weighted_rrf
from app.retrieval.pipeline import TABLE_REL_MARGIN, retrieve
from app.retrieval.rewrite import Rewrite
from app.retrieval.table_index import (
    academic_year_tokens,
    build_table_index_texts,
    detect_table_group_headers,
    format_table_index_text,
    strip_chunk_prefix,
)
from app.retrieval.vector import (
    embed_missing,
    refresh_table_embeddings,
    restore_table_embeddings,
    vector_search_tables,
)
from tests.test_versions import test_db  # noqa: F401  (pytest fixture)


def _unit_vec(slot: int, *, weight_slot: tuple[int, float] | None = None, dim: int = 1024) -> list[float]:
    v = [0.0] * dim
    v[slot] = 1.0
    if weight_slot is not None:
        idx, w = weight_slot
        v[idx] = w
    norm = sum(x * x for x in v) ** 0.5
    return [x / norm for x in v]


class RecordingEmbedder:
    """确定性模拟向量模型：记录实际送入编码的文本，并按关键词映射到正交/受控向量。"""

    def __init__(self, name: str = "fake-bge", *, salt: int = 0, fixed_map: dict[str, list[float]] | None = None):
        self.name = name
        self.salt = salt
        self.fixed_map = fixed_map or {}
        self.seen: list[str] = []

    def encode(self, texts: list[str]) -> list[list[float]]:
        self.seen.extend(texts)
        out: list[list[float]] = []
        for t in texts:
            if t in self.fixed_map:
                out.append(self.fixed_map[t])
                continue
            digest = hashlib.sha256(f"{self.salt}:{t}".encode("utf-8")).digest()
            slot = 10 + (int.from_bytes(digest[:2], "big") % 900)
            out.append(_unit_vec(slot))
        return out


def _seed_doc(
    conn,
    doc_id: str,
    *,
    family_id: str,
    title: str,
    sections: list[Section],
    chunks: list[Chunk],
    access: str = "public",
    academic_year: str | None = None,
    validity: str = "active",
    lang: str = "en",
) -> None:
    rec = DocRecord(
        doc_id=doc_id,
        title=title,
        type="pdf",
        lang=lang,
        version="1.0",
        validity=validity,
        access=access,
        url="https://example.edu/" + doc_id,
        local_path=f"docs/{doc_id}.pdf",
        sha256="0" * 64,
        downloaded_at="2026-09-01",
        publisher="Centrale Lille",
        path=Path(f"docs/{doc_id}.pdf"),
    )
    write_document(conn, rec, sections, chunks)
    with conn.transaction():
        conn.execute(
            "INSERT INTO document_family (family_id, title, publisher, doc_kind) "
            "VALUES (%s, %s, %s, 'guide') ON CONFLICT (family_id) DO UPDATE SET title = EXCLUDED.title",
            (family_id, title, "Centrale Lille"),
        )
        conn.execute(
            "UPDATE document_version SET family_id = %s, academic_year = %s, validity = %s, "
            "version_status = 'confirmed', checked_at = %s WHERE doc_id = %s",
            (family_id, academic_year, validity, date(2026, 12, 11), doc_id),
        )


# ---------- 纯函数单元测试 ----------


def test_strip_chunk_prefix_and_academic_year_tokens():
    assert strip_chunk_prefix("[CREDIT SYSTEM › Tableau] Beginning | 1 Feb") == "Beginning | 1 Feb"
    assert strip_chunk_prefix("No prefix row | value") == "No prefix row | value"
    assert academic_year_tokens("2025-26") == "2025-26 2025-2026"
    assert academic_year_tokens("2026-27") == "2026-27 2026-2027"
    assert academic_year_tokens(None) == ""
    assert academic_year_tokens("2026") == "2026"


def test_detect_table_group_headers_multicolumn_and_ordering():
    # 故意打乱输入顺序，验证按 seq 排序
    rows = [
        ("c4", 4, "[T] Beginning of semester | ITEEM: Feb 2 | IG2I: Feb 9"),
        ("c2", 2, "[T] Beginning of semester | ITEEM: Sep 1 | IG2I: Sep 8"),
        ("c3", 3, "[T] Col: SPRING SEMESTER"),
        ("c1", 1, "[T] AUTUMN SEMESTER"),
    ]
    groups = detect_table_group_headers(rows)
    assert groups == {"c2": "AUTUMN SEMESTER", "c4": "SPRING SEMESTER"}


def test_detect_table_group_headers_single_column_ignored():
    rows = [
        ("c1", 1, "[T] AUTUMN SEMESTER"),
        ("c2", 2, "[T] Beginning of semester: September 1"),
        ("c3", 3, "[T] End of semester: January 20"),
    ]
    assert detect_table_group_headers(rows) == {}


def test_format_table_index_text_replaces_noisy_prefix_only_in_index():
    raw = "[CREDIT SYSTEM › Tableau : 2/4] Beginning of semester | ITEEM: Feb 2 | IG2I: Feb 9"
    indexed = format_table_index_text(
        raw,
        title="Exchange Fact Sheet",
        academic_year="2026-27",
        group_header="SPRING SEMESTER",
    )
    assert indexed == (
        "[Exchange Fact Sheet | 2026-27 2026-2027 | SPRING SEMESTER] "
        "Beginning of semester | ITEEM: Feb 2 | IG2I: Feb 9"
    )
    assert raw.startswith("[CREDIT SYSTEM")


def test_weighted_rrf_and_rrf_compat():
    a = [("x", 10.0), ("w", 5.0)]
    b = [("y", 0.9), ("z", 0.8)]
    assert rrf(a, b) == weighted_rrf([(1.0, a), (1.0, b)])
    boosted = weighted_rrf([(2.0, a), (1.0, b), (0.0, [("z", 1.0)]), (1.0, [])])
    assert [cid for cid, _ in boosted[:2]] == ["x", "w"]
    assert boosted[0][1] == pytest.approx(2.0 / 61)
    assert dict(boosted)["y"] == pytest.approx(1.0 / 61)


# ---------- 临时数据库集成测试 ----------


def test_table_index_consistency_across_bm25_embed_missing_and_refresh(test_db):
    sec_tbl = Section("d1#t1", "d1", None, 1, "table", "Tableau", ["CREDIT SYSTEM", "Tableau"], None, 2, 2)
    sec_txt = Section("d1#h1", "d1", None, 1, "heading", "Housing", ["Housing"], None, 3, 3)
    raw_hdr = "[CREDIT SYSTEM › Tableau] SPRING SEMESTER"
    raw_row = "[CREDIT SYSTEM › Tableau] Beginning of semester | ITEEM: Feb 2 | IG2I: Feb 9"
    raw_prose = "[Housing] Student residence applications open in May."
    chunks = [
        Chunk("d1#t1:1", "d1#t1", 1, raw_hdr, "en", len(raw_hdr)),
        Chunk("d1#t1:2", "d1#t1", 2, raw_row, "en", len(raw_row)),
        Chunk("d1#h1:1", "d1#h1", 1, raw_prose, "en", len(raw_prose)),
    ]
    _seed_doc(
        test_db,
        "d1",
        family_id="fs",
        title="Exchange Fact Sheet",
        sections=[sec_tbl, sec_txt],
        chunks=chunks,
        academic_year="2026-27",
    )

    expected_row_idx = (
        "[Exchange Fact Sheet | 2026-27 2026-2027 | SPRING SEMESTER] "
        "Beginning of semester | ITEEM: Feb 2 | IG2I: Feb 9"
    )

    # 1. build_table_index_texts 全量与部分 chunk_ids 结果一致（增量补算也能继承分组标题）
    full_map = build_table_index_texts(test_db, include_private=True)
    partial_map = build_table_index_texts(test_db, include_private=True, chunk_ids=["d1#t1:2"])
    assert full_map["d1#t1:2"] == expected_row_idx
    assert partial_map == {"d1#t1:2": expected_row_idx}

    # 2. BM25 建索引使用统一表格检索表示（可按 SPRING SEMESTER + 2026-2027 命中表格行）
    bm25 = build_index(test_db, include_private=False)
    hits = [cid for cid, _ in bm25.search("SPRING SEMESTER 2026-2027 Beginning", k=5)]
    assert "d1#t1:2" in hits

    # 3. 模拟增量入库：先写入 d1#t1:1 的向量，只留 d1#t1:2 和正文 chunk 缺失，验证 embed_missing 编码文本一致
    with test_db.transaction():
        test_db.execute(
            "INSERT INTO embedding (chunk_id, model, vector) VALUES (%s, %s, %s::vector)",
            ("d1#t1:1", "fake-bge", to_pgvector(_unit_vec(1))),
        )
    emb_new = RecordingEmbedder("fake-bge", salt=1)
    assert embed_missing(test_db, emb_new) == 2
    assert expected_row_idx in emb_new.seen
    assert raw_prose in emb_new.seen

    # 4. 选择性刷新表格向量：与 embed_missing 编码文本完全一致，且不改动正文向量与 chunk.text 原文
    prose_vec_before = test_db.execute(
        "SELECT vector::text FROM embedding WHERE chunk_id = 'd1#h1:1' AND model = 'fake-bge'"
    ).fetchone()[0]
    emb_ref = RecordingEmbedder("fake-bge", salt=2)
    assert refresh_table_embeddings(test_db, emb_ref) == 2
    assert expected_row_idx in emb_ref.seen
    assert raw_prose not in emb_ref.seen

    prose_vec_after = test_db.execute(
        "SELECT vector::text FROM embedding WHERE chunk_id = 'd1#h1:1' AND model = 'fake-bge'"
    ).fetchone()[0]
    assert prose_vec_after == prose_vec_before

    raw_in_db = test_db.execute("SELECT text FROM chunk WHERE chunk_id = 'd1#t1:2'").fetchone()[0]
    assert raw_in_db == raw_row


def test_refresh_table_embeddings_backup_and_restore_rollback(test_db, tmp_path: Path):
    sec_tbl = Section("d2#t1", "d2", None, 1, "table", "Tableau", ["Tableau"], None, 1, 1)
    sec_txt = Section("d2#h1", "d2", None, 1, "heading", "Note", ["Note"], None, 2, 2)
    chunks = [
        Chunk("d2#t1:1", "d2#t1", 1, "[Tableau] SPRING SEMESTER", "en", 25),
        Chunk("d2#t1:2", "d2#t1", 2, "[Tableau] Start | ITEEM: Feb 2", "en", 30),
        Chunk("d2#h1:1", "d2#h1", 1, "[Note] General info.", "en", 20),
    ]
    _seed_doc(
        test_db,
        "d2",
        family_id="fs2",
        title="Fact Sheet",
        sections=[sec_tbl, sec_txt],
        chunks=chunks,
        academic_year="2026-27",
    )

    # 初始状态：d2#t1:1 和正文块已有旧向量，d2#t1:2 故意留空，验证回滚连“原本无向量”也能精确还原
    with test_db.transaction():
        test_db.execute(
            "INSERT INTO embedding (chunk_id, model, vector) VALUES (%s, %s, %s::vector), (%s, %s, %s::vector)",
            ("d2#t1:1", "fake-bge", to_pgvector(_unit_vec(5)), "d2#h1:1", "fake-bge", to_pgvector(_unit_vec(6))),
        )
    orig_in_db = dict(
        test_db.execute("SELECT chunk_id, vector::text FROM embedding WHERE model = 'fake-bge'").fetchall()
    )

    backup = tmp_path / "backups" / "table_backup.json"
    emb_new = RecordingEmbedder("fake-bge", salt=99)
    assert refresh_table_embeddings(test_db, emb_new, backup_path=backup) == 2
    assert backup.exists()
    meta = json.loads(backup.read_text(encoding="utf-8"))
    assert meta["version"] == 1 and meta["count"] == 1
    assert set(meta["table_chunk_ids"]) == {"d2#t1:1", "d2#t1:2"}
    assert meta["missing_chunk_ids"] == ["d2#t1:2"]
    assert isinstance(meta.get("sha256"), str) and len(meta["sha256"]) == 64

    # 刷新后两个表格块都有新向量，正文块不变
    after_refresh = dict(
        test_db.execute("SELECT chunk_id, vector::text FROM embedding WHERE model = 'fake-bge'").fetchall()
    )
    assert set(after_refresh) == {"d2#t1:1", "d2#t1:2", "d2#h1:1"}
    assert after_refresh["d2#t1:1"] != orig_in_db["d2#t1:1"]
    assert after_refresh["d2#h1:1"] == orig_in_db["d2#h1:1"]

    # 执行回滚：d2#t1:1 恢复原向量，d2#t1:2 被删回原本缺失状态，正文块不变
    assert restore_table_embeddings(test_db, backup) == 1
    after_restore = dict(
        test_db.execute("SELECT chunk_id, vector::text FROM embedding WHERE model = 'fake-bge'").fetchall()
    )
    assert after_restore == orig_in_db


def test_vector_search_tables_exact_scan_and_access_isolation(test_db):
    # 插入 55 条高相似正文块（超过 HNSW 默认 ef_search=40），确保普通全局 HNSW 扫描会被非表格块占满，
    # 而 vector_search_tables 通过 MATERIALIZED 精确扫描仍能召回公开表格块，且严格隔离非公开表格块。
    prose_sec = Section("pub#h1", "pub", None, 1, "heading", "Prose", ["Prose"], None, 1, 1)
    tbl_sec = Section("pub#t1", "pub", None, 1, "table", "Tbl", ["Tbl"], None, 2, 2)
    pub_chunks = [
        Chunk(f"pub#h1:{i}", "pub#h1", i, f"[Prose] item {i}", "en", 16)
        for i in range(1, 56)
    ] + [
        Chunk("pub#t1:1", "pub#t1", 1, "[Tbl] Start | ITEEM: Feb 2", "en", 26),
    ]
    _seed_doc(
        test_db,
        "pub",
        family_id="pub",
        title="Public Doc",
        sections=[prose_sec, tbl_sec],
        chunks=pub_chunks,
        access="public",
    )

    priv_sec = Section("priv#t1", "priv", None, 1, "table", "PrivTbl", ["PrivTbl"], None, 1, 1)
    priv_chunks = [Chunk("priv#t1:1", "priv#t1", 1, "[PrivTbl] Secret | Jan 1", "en", 24)]
    _seed_doc(
        test_db,
        "priv",
        family_id="priv",
        title="Private Doc",
        sections=[priv_sec],
        chunks=priv_chunks,
        access="private",
    )

    q_vec = _unit_vec(0)
    prose_vec = _unit_vec(0, weight_slot=(1, 0.05))      # sim ≈ 0.9988（极高）
    pub_tbl_vec = _unit_vec(0, weight_slot=(2, 0.5))     # sim ≈ 0.8944（排在 55 条正文块之后）
    priv_tbl_vec = _unit_vec(0, weight_slot=(3, 0.01))   # sim ≈ 0.9999（私有表格块最高）

    with test_db.transaction(), test_db.cursor() as cur:
        cur.executemany(
            "INSERT INTO embedding (chunk_id, model, vector) VALUES (%s, %s, %s::vector)",
            [(f"pub#h1:{i}", "fake-bge", to_pgvector(prose_vec)) for i in range(1, 56)]
            + [
                ("pub#t1:1", "fake-bge", to_pgvector(pub_tbl_vec)),
                ("priv#t1:1", "fake-bge", to_pgvector(priv_tbl_vec)),
            ],
        )

    pub_res = vector_search_tables(test_db, q_vec, "fake-bge", k=12, include_private=False)
    assert [cid for cid, _ in pub_res] == ["pub#t1:1"]

    all_res = vector_search_tables(test_db, q_vec, "fake-bge", k=12, include_private=True)
    assert [cid for cid, _ in all_res] == ["priv#t1:1", "pub#t1:1"]


def test_pipeline_bal_weight_and_rel_margin_table_branch(test_db):
    sec_tbl = Section("fs#t1", "fs", None, 1, "table", "Tbl", ["CREDIT SYSTEM", "Tbl"], None, 2, 2)
    sec_p1 = Section("p1#h1", "p1", None, 1, "heading", "Intro", ["Intro"], None, 1, 1)
    sec_p2 = Section("p2#h1", "p2", None, 1, "heading", "Guide", ["Guide"], None, 1, 1)
    raw_tbl_row = "[CREDIT SYSTEM › Tbl] Beginning of semester | ITEEM: Feb 2 | IG2I: Feb 9"
    _seed_doc(
        test_db,
        "fs",
        family_id="fs",
        title="Exchange Fact Sheet",
        sections=[sec_tbl],
        chunks=[
            Chunk("fs#t1:1", "fs#t1", 1, "[CREDIT SYSTEM › Tbl] SPRING SEMESTER", "en", 37),
            Chunk("fs#t1:2", "fs#t1", 2, raw_tbl_row, "en", len(raw_tbl_row)),
        ],
        academic_year="2026-27",
    )
    _seed_doc(
        test_db,
        "p1",
        family_id="p1",
        title="Distractor One",
        sections=[sec_p1],
        chunks=[Chunk("p1#h1:1", "p1#h1", 1, "[Intro] spring semester calendar welcome dates", "en", 46)],
    )
    _seed_doc(
        test_db,
        "p2",
        family_id="p2",
        title="Distractor Two",
        sections=[sec_p2],
        chunks=[Chunk("p2#h1:1", "p2#h1", 1, "[Guide] spring semester orientation schedule", "en", 44)],
    )

    # 构造可控向量：
    # - 中文原查询 q0（BM25 零命中）：与 p1 相似 0.995，与表格行 fs#t1:2 相似 0.985（差距 0.01 <= TABLE_REL_MARGIN=0.02）
    # - 英文改写 rw1：BM25 + 向量都把干扰正文 p1 排第一，把表格行排后面
    # - 非表格查询 q_prose：与 p2 相似 1.0，与表格行相似 0.70（差距 0.30 > 0.02，表格分支不触发）
    q0 = "春季学期什么时候开学？"
    rw1 = "spring semester calendar welcome dates"
    q_prose = "orientation schedule"

    v_q0 = _unit_vec(0)
    v_p1 = _unit_vec(0, weight_slot=(1, 0.10))       # cos(q0, p1) ≈ 0.9950
    v_tbl_row = _unit_vec(0, weight_slot=(2, 0.17))  # cos(q0, tbl) ≈ 0.9859 (gap ≈ 0.009 < 0.02)
    v_tbl_hdr = _unit_vec(5)
    v_p2 = _unit_vec(3)
    v_rw1 = _unit_vec(1)                             # rw1 向量更偏向 p1（slot 1）而非 tbl（slot 2）

    with test_db.transaction(), test_db.cursor() as cur:
        cur.executemany(
            "INSERT INTO embedding (chunk_id, model, vector) VALUES (%s, %s, %s::vector)",
            [
                ("fs#t1:1", "fake-bge", to_pgvector(v_tbl_hdr)),
                ("fs#t1:2", "fake-bge", to_pgvector(v_tbl_row)),
                ("p1#h1:1", "fake-bge", to_pgvector(v_p1)),
                ("p2#h1:1", "fake-bge", to_pgvector(v_p2)),
            ],
        )

    bm25 = build_index(test_db, include_private=False)
    emb = RecordingEmbedder("fake-bge", fixed_map={q0: v_q0, rw1: v_rw1, q_prose: v_p2})

    # Case 1：中文原查询 + 英文改写，bal + rel.02 共同把表格行推到第 1，且原文与引用编号完全保持原样
    res = retrieve(
        test_db,
        bm25,
        lambda: emb,
        "fake-bge",
        q0,
        k=3,
        mode="hybrid",
        use_rewrite=True,
        include_private=False,
        has_vectors=True,
        rw=Rewrite(q0, [rw1], "llm"),
        versions=False,
    )
    assert res.hits[0].section_id == "fs#t1"
    assert res.hits[0].citation == "[fs · Exchange Fact Sheet · Tbl · p.2 · 1.0]"
    assert res.hits[0].text.startswith("[CREDIT SYSTEM › Tbl]")
    assert "Beginning of semester | ITEEM: Feb 2 | IG2I: Feb 9" in res.hits[0].text
    assert "2026-2027" not in res.hits[0].text

    # Case 2：非表格查询（表格余弦低于 top1_sim - TABLE_REL_MARGIN），表格分支静默，p2 稳居第 1
    res_prose = retrieve(
        test_db,
        bm25,
        lambda: emb,
        "fake-bge",
        q_prose,
        k=2,
        mode="hybrid",
        use_rewrite=False,
        include_private=False,
        has_vectors=True,
        rw=Rewrite(q_prose),
        versions=False,
    )
    assert res_prose.hits[0].section_id == "p2#h1"
    assert TABLE_REL_MARGIN == pytest.approx(0.02)


def test_version_rules_default_false_and_explicit_true_with_refreshed_tables(test_db):
    assert settings.version_rules is False

    # 同族两学年 Fact Sheet：2025-26（archived）和 2026-27（active）
    for did, ay, val, dates_txt in [
        ("fs25", "2025-26", "archived", "ITEEM: Feb 3 2026 | IG2I: Feb 10 2026"),
        ("fs26", "2026-27", "active", "ITEEM: Feb 1 2027 | IG2I: Feb 8 2027"),
    ]:
        sec = Section(f"{did}#t1", did, None, 1, "table", "Tbl", ["Tbl"], None, 2, 2)
        chunks = [
            Chunk(f"{did}#t1:1", f"{did}#t1", 1, "[Tbl] SPRING SEMESTER", "en", 21),
            Chunk(f"{did}#t1:2", f"{did}#t1", 2, f"[Tbl] Beginning of semester | {dates_txt}", "en", 60),
        ]
        _seed_doc(
            test_db,
            did,
            family_id="exchange-fs",
            title="Exchange Fact Sheet",
            sections=[sec],
            chunks=chunks,
            academic_year=ay,
            validity=val,
        )

    # 给两份表格行接近的向量，方便 apply_versions 的 _nearest_chunk 跨版本对齐
    v_row = _unit_vec(10)
    v_hdr = _unit_vec(11)
    q_cur = "春季学期什么时候开学？"
    q_old = "2025-26 学年春季学期什么时候开学？"
    emb = RecordingEmbedder(
        "fake-bge",
        fixed_map={
            "[Exchange Fact Sheet | 2025-26 2025-2026] SPRING SEMESTER": v_hdr,
            "[Exchange Fact Sheet | 2025-26 2025-2026 | SPRING SEMESTER] Beginning of semester | ITEEM: Feb 3 2026 | IG2I: Feb 10 2026": v_row,
            "[Exchange Fact Sheet | 2026-27 2026-2027] SPRING SEMESTER": v_hdr,
            "[Exchange Fact Sheet | 2026-27 2026-2027 | SPRING SEMESTER] Beginning of semester | ITEEM: Feb 1 2027 | IG2I: Feb 8 2027": _unit_vec(10, weight_slot=(12, 0.05)),
            q_cur: v_row,
            q_old: v_row,
        },
    )
    assert refresh_table_embeddings(test_db, emb) == 4
    bm25 = build_index(test_db, include_private=False)

    # 未指定学年且 as_of=2026-12-11（属于 2026-27）：现行 2026-27 排在归档 2025-26 前面
    r_cur = retrieve(
        test_db,
        bm25,
        lambda: emb,
        "fake-bge",
        q_cur,
        k=4,
        mode="hybrid",
        use_rewrite=False,
        include_private=False,
        has_vectors=True,
        rw=Rewrite(q_cur),
        versions=True,
        as_of=date(2026, 12, 11),
    )
    assert r_cur.hits[0].doc_id == "fs26"

    # 明确询问 2025-26 学年：历史 2025-26 排在 2026-27 前面
    r_old = retrieve(
        test_db,
        bm25,
        lambda: emb,
        "fake-bge",
        q_old,
        k=4,
        mode="hybrid",
        use_rewrite=False,
        include_private=False,
        has_vectors=True,
        rw=Rewrite(q_old),
        versions=True,
        as_of=date(2026, 12, 11),
    )
    assert r_old.hits[0].doc_id == "fs25"


def test_ingest_cli_refresh_and_restore_table_embeddings(test_db, tmp_path: Path, monkeypatch):
    import sys
    import app.ingest.__main__ as ingest_cli

    sec_tbl = Section("cli#t1", "cli", None, 1, "table", "Tbl", ["Tbl"], None, 1, 1)
    chunks = [Chunk("cli#t1:1", "cli#t1", 1, "[Tbl] Start | Feb 2", "en", 19)]
    _seed_doc(
        test_db,
        "cli",
        family_id="cli",
        title="CLI Fact Sheet",
        sections=[sec_tbl],
        chunks=chunks,
        academic_year="2026-27",
    )
    with test_db.transaction():
        test_db.execute(
            "INSERT INTO embedding (chunk_id, model, vector) VALUES (%s, %s, %s::vector)",
            ("cli#t1:1", "fake-cli-bge", to_pgvector(_unit_vec(7))),
        )
    orig_vec = test_db.execute(
        "SELECT vector::text FROM embedding WHERE chunk_id = 'cli#t1:1' AND model = 'fake-cli-bge'"
    ).fetchone()[0]

    class _NoCloseConn:
        def __init__(self, inner):
            self._inner = inner

        def close(self):
            return None

        def __getattr__(self, name):
            return getattr(self._inner, name)

    backup = tmp_path / "cli_backup.json"
    monkeypatch.setattr(settings, "embedding_model", "fake-cli-bge")
    monkeypatch.setattr(ingest_cli, "connect", lambda: _NoCloseConn(test_db))
    monkeypatch.setattr(ingest_cli, "get_embedder", lambda m: RecordingEmbedder(m, salt=55))

    monkeypatch.setattr(
        sys,
        "argv",
        ["app.ingest", "--db", "--refresh-table-embeddings", "--backup-embeddings", str(backup)],
    )
    ingest_cli.main()
    assert backup.exists()
    refreshed_vec = test_db.execute(
        "SELECT vector::text FROM embedding WHERE chunk_id = 'cli#t1:1' AND model = 'fake-cli-bge'"
    ).fetchone()[0]
    assert refreshed_vec != orig_vec

    monkeypatch.setattr(
        sys,
        "argv",
        ["app.ingest", "--db", "--restore-embeddings", str(backup)],
    )
    ingest_cli.main()
    restored_vec = test_db.execute(
        "SELECT vector::text FROM embedding WHERE chunk_id = 'cli#t1:1' AND model = 'fake-cli-bge'"
    ).fetchone()[0]
    assert restored_vec == orig_vec


def test_refresh_atomic_on_second_batch_failure_and_protects_existing_backup(test_db, tmp_path: Path):
    """Codex P0 复现回归：两条表格向量 batch=1 时第二批编码失败，不得提交第一批；重复执行不得覆盖原始备份。"""
    sec_tbl = Section("f1#t1", "f1", None, 1, "table", "Tbl", ["Tbl"], None, 1, 1)
    chunks = [
        Chunk("f1#t1:1", "f1#t1", 1, "[Tbl] SPRING SEMESTER", "en", 21),
        Chunk("f1#t1:2", "f1#t1", 2, "[Tbl] Start | ITEEM: Feb 2", "en", 26),
    ]
    _seed_doc(
        test_db,
        "f1",
        family_id="f1",
        title="Fact Sheet",
        sections=[sec_tbl],
        chunks=chunks,
        academic_year="2026-27",
    )
    with test_db.transaction():
        test_db.execute(
            "INSERT INTO embedding (chunk_id, model, vector) VALUES (%s, %s, %s::vector), (%s, %s, %s::vector)",
            ("f1#t1:1", "fake-bge", to_pgvector(_unit_vec(21)), "f1#t1:2", "fake-bge", to_pgvector(_unit_vec(22))),
        )
    orig_in_db = dict(
        test_db.execute("SELECT chunk_id, vector::text FROM embedding WHERE model = 'fake-bge'").fetchall()
    )

    class FailOnSecondBatchEmbedder:
        name = "fake-bge"

        def __init__(self):
            self.calls = 0

        def encode(self, texts: list[str]) -> list[list[float]]:
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("simulated second batch failure")
            return [_unit_vec(30 + i) for i in range(len(texts))]

    backup = tmp_path / "orig_backup.json"
    with pytest.raises(RuntimeError, match="simulated second batch failure"):
        refresh_table_embeddings(test_db, FailOnSecondBatchEmbedder(), batch=1, backup_path=backup)

    # 第二批失败后：第一批未提交，两条原向量全部保持不变，且未写出损坏/多余备份
    after_fail = dict(
        test_db.execute("SELECT chunk_id, vector::text FROM embedding WHERE model = 'fake-bge'").fetchall()
    )
    assert after_fail == orig_in_db
    assert not backup.exists()

    # 修复后使用原备份路径重试成功，两条均刷新并生成完整原始备份
    assert refresh_table_embeddings(test_db, RecordingEmbedder("fake-bge", salt=77), batch=1, backup_path=backup) == 2
    assert backup.exists()
    backup_bytes = backup.read_bytes()
    after_ok = dict(
        test_db.execute("SELECT chunk_id, vector::text FROM embedding WHERE model = 'fake-bge'").fetchall()
    )
    assert after_ok["f1#t1:1"] != orig_in_db["f1#t1:1"]
    assert after_ok["f1#t1:2"] != orig_in_db["f1#t1:2"]

    # 再次使用同一备份路径执行刷新：必须拒绝覆盖原始备份且不改动数据库
    with pytest.raises(FileExistsError):
        refresh_table_embeddings(test_db, RecordingEmbedder("fake-bge", salt=88), batch=1, backup_path=backup)
    assert backup.read_bytes() == backup_bytes
    assert dict(
        test_db.execute("SELECT chunk_id, vector::text FROM embedding WHERE model = 'fake-bge'").fetchall()
    ) == after_ok

    # 用原始备份回滚：两条向量完整还原为最初状态
    assert restore_table_embeddings(test_db, backup) == 2
    assert dict(
        test_db.execute("SELECT chunk_id, vector::text FROM embedding WHERE model = 'fake-bge'").fetchall()
    ) == orig_in_db


def test_restore_rejects_incomplete_tampered_and_out_of_bounds_backups(test_db, tmp_path: Path):
    """Codex P0 复现回归：count 与 embeddings 不一致、校验和不匹配或含非表格/不存在 chunk 的备份不得破坏数据库。"""
    sec_tbl = Section("b1#t1", "b1", None, 1, "table", "Tbl", ["Tbl"], None, 1, 1)
    sec_txt = Section("b1#h1", "b1", None, 1, "heading", "Note", ["Note"], None, 2, 2)
    chunks = [
        Chunk("b1#t1:1", "b1#t1", 1, "[Tbl] SPRING SEMESTER", "en", 21),
        Chunk("b1#t1:2", "b1#t1", 2, "[Tbl] Start | ITEEM: Feb 2", "en", 26),
        Chunk("b1#h1:1", "b1#h1", 1, "[Note] Prose text.", "en", 18),
    ]
    _seed_doc(
        test_db,
        "b1",
        family_id="b1",
        title="Fact Sheet",
        sections=[sec_tbl, sec_txt],
        chunks=chunks,
        academic_year="2026-27",
    )
    with test_db.transaction():
        test_db.execute(
            "INSERT INTO embedding (chunk_id, model, vector) VALUES "
            "(%s, %s, %s::vector), (%s, %s, %s::vector), (%s, %s, %s::vector)",
            (
                "b1#t1:1", "fake-bge", to_pgvector(_unit_vec(41)),
                "b1#t1:2", "fake-bge", to_pgvector(_unit_vec(42)),
                "b1#h1:1", "fake-bge", to_pgvector(_unit_vec(43)),
            ),
        )
    orig_in_db = dict(
        test_db.execute("SELECT chunk_id, vector::text FROM embedding WHERE model = 'fake-bge'").fetchall()
    )

    def _assert_rejected(name: str, payload: dict, *, match: str | None = None) -> None:
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            restore_table_embeddings(test_db, p)
        cur = dict(
            test_db.execute("SELECT chunk_id, vector::text FROM embedding WHERE model = 'fake-bge'").fetchall()
        )
        assert cur == orig_in_db

    # 1. Codex 精确复现：count=2 但 embeddings 为空，不得删除两条已有向量
    _assert_rejected("count_mismatch", {
        "version": 1,
        "model": "fake-bge",
        "count": 2,
        "table_chunk_ids": ["b1#t1:1", "b1#t1:2"],
        "embeddings": [],
    }, match="count")

    # 1b. count=0 且 embeddings 为空，但缺少 missing_chunk_ids 显式声明，也不得隐式删除已有向量
    _assert_rejected("implicit_delete_without_missing_declaration", {
        "version": 1,
        "model": "fake-bge",
        "count": 0,
        "table_chunk_ids": ["b1#t1:1", "b1#t1:2"],
        "embeddings": [],
    }, match="missing_chunk_ids")

    # 2. 真实备份被篡改（即使同时把 count 改为 0、embeddings 置空，sha256 与 missing_chunk_ids 仍会拦截）
    real_backup = tmp_path / "real_backup.json"
    assert refresh_table_embeddings(test_db, RecordingEmbedder("fake-bge", salt=101), backup_path=real_backup) == 2
    refreshed_in_db = dict(
        test_db.execute("SELECT chunk_id, vector::text FROM embedding WHERE model = 'fake-bge'").fetchall()
    )
    tampered = json.loads(real_backup.read_text(encoding="utf-8"))
    tampered["count"] = 0
    tampered["embeddings"] = []
    tampered["missing_chunk_ids"] = ["b1#t1:1", "b1#t1:2"]
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps(tampered, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        restore_table_embeddings(test_db, tampered_path)
    assert dict(
        test_db.execute("SELECT chunk_id, vector::text FROM embedding WHERE model = 'fake-bge'").fetchall()
    ) == refreshed_in_db

    # 先合法恢复回 orig_in_db，再测越界场景
    assert restore_table_embeddings(test_db, real_backup) == 2
    assert dict(
        test_db.execute("SELECT chunk_id, vector::text FROM embedding WHERE model = 'fake-bge'").fetchall()
    ) == orig_in_db

    # 3. 越界：table_chunk_ids 包含正文块 b1#h1:1（试图删除或覆盖非表格向量）
    _assert_rejected("non_table_chunk", {
        "version": 1,
        "model": "fake-bge",
        "count": 0,
        "table_chunk_ids": ["b1#h1:1"],
        "missing_chunk_ids": ["b1#h1:1"],
        "embeddings": [],
    }, match="非表格块")

    # 4. 越界：table_chunk_ids 包含当前库不存在的 chunk_id
    _assert_rejected("unknown_chunk", {
        "version": 1,
        "model": "fake-bge",
        "count": 0,
        "table_chunk_ids": ["ghost#t1:1"],
        "missing_chunk_ids": ["ghost#t1:1"],
        "embeddings": [],
    }, match="不存在")

    # 5. 越界：embeddings 条目不在 table_chunk_ids 范围内
    _assert_rejected("entry_outside_scope", {
        "version": 1,
        "model": "fake-bge",
        "count": 1,
        "table_chunk_ids": ["b1#t1:1"],
        "embeddings": [{"chunk_id": "b1#t1:2", "model": "fake-bge", "vector": orig_in_db["b1#t1:2"]}],
    })

    # 6. 越界：条目 model 与顶层 model 不一致
    _assert_rejected("model_mismatch", {
        "version": 1,
        "model": "fake-bge",
        "count": 1,
        "table_chunk_ids": ["b1#t1:1"],
        "embeddings": [{"chunk_id": "b1#t1:1", "model": "other-model", "vector": orig_in_db["b1#t1:1"]}],
    })

    # 7. 缺失 table_chunk_ids 或非法 vector 文本
    _assert_rejected("missing_table_chunk_ids", {
        "version": 1,
        "model": "fake-bge",
        "count": 0,
        "embeddings": [],
    })
    _assert_rejected("bad_vector_text", {
        "version": 1,
        "model": "fake-bge",
        "count": 1,
        "table_chunk_ids": ["b1#t1:1"],
        "embeddings": [{"chunk_id": "b1#t1:1", "model": "fake-bge", "vector": "[NaN]"}],
    })
