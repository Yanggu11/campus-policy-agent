"""T08-M3 主动追问测试：V/T/C 规则、分组行回查、学年版本补充、严格打字恢复/取消、EC-Lille 缺值与临时库集成。

固定测试数据采用公开开发侧 Fact Sheet（cl-002 / cl-152）与校区安全文档（cl-090 / cl-091）的真实块结构，
以及临时库构造的并行批次族（不触碰测试集候选池，0 次付费模型调用）。
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.agent.run as run_mod
import app.answer as ans_mod
import app.main as main
from app.agent.ambiguity import (
    build_clarify_payload,
    detect_asked_table_items,
    detect_grouping_semester,
    detect_row_table_item,
    evaluate_gate,
    format_row_semester_note,
    is_full_new_question,
    parse_typed_clarify_reply,
)
from app.agent.chat import ChatService
from app.agent.slots import SLOT_NAMES, extract_slots
from app.config import settings
from app.ingest.chunker import Chunk
from app.ingest.manifest import DocRecord
from app.ingest.models import Section
from app.ingest.store import write_document
from app.retrieval.bm25 import build_index
from app.retrieval.hits import Hit
from app.retrieval.pipeline import Result
from app.retrieval.rewrite import Rewrite
from tests.test_versioning import vec
from tests.test_versions import test_db  # noqa: F401


AS_OF = date(2026, 12, 11)

# 公开 Fact Sheet 真实表格块格式（cl-002: 2026-27，cl-152: 2025-26）
FS_26_PREFIX = "[CREDIT SYSTEM › Tableau : École Centrale de Lille / ENSCL / ITEEM / IG2I / Master’s programmes]"
FS_26_CHUNKS = [
    (0, f"{FS_26_PREFIX} École Centrale de Lille: AUTUMN SEMESTER"),
    (1, f"{FS_26_PREFIX} École Centrale de Lille: Nomination deadline | ENSCL: April 15, 2026 | ITEEM: April 15, 2026 | IG2I: April 15, 2026 | Master’s programmes: April 15, 2026"),
    (4, f"{FS_26_PREFIX} École Centrale de Lille: Start of the semester | ENSCL: Beginning of September, 2026 | ITEEM: Beginning of September, 2026 | IG2I: Beginning of September, 2026 | Master’s programmes: Beginning of September, 2026"),
    (7, f"{FS_26_PREFIX} École Centrale de Lille: SPRING SEMESTER"),
    (8, f"{FS_26_PREFIX} École Centrale de Lille: Nomination deadline | ENSCL: October 15, 2026 | ITEEM: October 15, 2026 | IG2I: October 15, 2026 | Master’s programmes: October 15, 2026"),
    (11, f"{FS_26_PREFIX} École Centrale de Lille: Start of the semester | ENSCL: Mid February, 2027 (Year 1 & 2) End of March, 2027 (Year 3) | ITEEM: Feb 8, 2027 (Year 1) Jan 13, 2027 (Year 2) Mar 1, 2027 (Year 3) | IG2I: Jan 25, 2027 (Year 3) Feb 3, 2027 (Year 4) Feb 8, 2027 (Year 5) | Master’s programmes: February 1, 2027"),
    (12, f"{FS_26_PREFIX} École Centrale de Lille: End of the semester | ENSCL: June 25, 2027 (Year 1 & 2) End of September, 2027 (Year 3) | ITEEM: End of August, 2027 (Year 1 & 2) End of September, 2027 (Year 3) | IG2I: May 14, 2027 (Year 3) July 2, 2027 (Year 4) Beginning of September, 2027 (Year 5) | Master’s programmes: June 30, 2027"),
]

FS_25_PREFIX = "[Tableau : École Centrale de Lille / ENSCL / ITEEM / IG2I / ETNI Master’s programmes]"
FS_25_CHUNKS = [
    (0, f"{FS_25_PREFIX} École Centrale de Lille: EL AUTUMN SEMESTER"),
    (4, f"{FS_25_PREFIX} École Centrale de Lille: Start of the semester | ENSCL: Sept 8, 2025 (Year 1) Sept 1st, 2025 (Year 2&3) | ITEEM: Sept 3, 2025 (Year 1) Sept 2, 2025 (Year 2) Sept 8, 2025 (Year 3) | IG2I: Sept 1, 2025 | ETNI Master’s programmes: Sept 1, 2025"),
    (7, f"{FS_25_PREFIX} École Centrale de Lille: SPRING SEMESTER"),
    (11, f"{FS_25_PREFIX} École Centrale de Lille: Start of the semester | ENSCL: Feb 16, 2026 (Year 1 & 2) March 30, 2026 (Year 3) | ITEEM: Feb 2, 2026 (Year 1) Jan 14, 2026 (Year 2) Mar 2, 2026 (Year 3) | IG2I: Jan 26, 2026 | ETNI Master’s programmes: Feb 2, 2026"),
]


def _make_hit(doc_id: str, section_id: str, seq: int, text: str, *, version: str | None = None,
              access: str = "public") -> Hit:
    cid = f"{section_id}:{seq}"
    return Hit(
        chunk_id=cid,
        score=0.9,
        text=text,
        lang="en",
        doc_id=doc_id,
        title=f"Doc {doc_id}",
        path=[f"Doc {doc_id}", "Table"],
        page=None,
        version=version,
        effective_from=None,
        validity="active",
        access=access,
        source_url="https://centralelille.fr/example",
        section_id=section_id,
        seq=seq,
        chunk_ids=[cid],
    )


def _seed_fact_sheet_db(conn):
    """在临时库写入公开 cl-002（2026-27）、cl-152（2025-26）及一个无分组行的表，用于真实 SQL 分组回查与版本工具测试。"""
    rec26 = DocRecord("cl-002", "Fact Sheet 2026-27", "pdf", "en", "public", Path("x"),
                      "https://centralelille.fr/fs26", "", "", local_path="raw/cl-002.pdf", sha256="1" * 64)
    sec26 = Section("cl-002#tbl", "cl-002", None, 1, "table", "Calendar", ["Fact Sheet 2026-27", "Calendar"])
    chunks26 = [Chunk(f"cl-002#tbl:{seq}", "cl-002#tbl", seq, txt, "en", len(txt)) for seq, txt in FS_26_CHUNKS]
    write_document(conn, rec26, [sec26], chunks26)

    rec25 = DocRecord("cl-152", "Fact Sheet 2025-26", "pdf", "en", "public", Path("x"),
                      "https://centralelille.fr/fs25", "", "", local_path="raw/cl-152.pdf", sha256="2" * 64)
    sec25 = Section("cl-152#tbl", "cl-152", None, 1, "table", "Calendar", ["Fact Sheet 2025-26", "Calendar"])
    chunks25 = [Chunk(f"cl-152#tbl:{seq}", "cl-152#tbl", seq, txt, "en", len(txt)) for seq, txt in FS_25_CHUNKS]
    write_document(conn, rec25, [sec25], chunks25)

    # 无学期分组行的多学院表格，用于验证已知学期时未知分组行不参与取值计数
    rec_unk = DocRecord("cl-unk", "Undated Table", "pdf", "en", "public", Path("x"),
                        "https://centralelille.fr/unk", "", "", local_path="raw/cl-unk.pdf", sha256="3" * 64)
    sec_unk = Section("cl-unk#tbl", "cl-unk", None, 1, "table", "Other", ["Undated Table", "Other"])
    unk_txt = f"{FS_26_PREFIX} École Centrale de Lille: Start of the semester | ENSCL: Date A | ITEEM: Date B | IG2I: Date C | Master’s programmes: Date D"
    write_document(conn, rec_unk, [sec_unk], [Chunk("cl-unk#tbl:1", "cl-unk#tbl", 1, unk_txt, "en", len(unk_txt))])

    conn.execute(
        "INSERT INTO document_family (family_id, title, doc_kind) VALUES (%s, %s, 'guide') ON CONFLICT DO NOTHING",
        ("fam-fs", "Fact Sheet"),
    )
    conn.execute("UPDATE document_version SET family_id='fam-fs', academic_year='2026-27', issued_on='2026-02-01' WHERE doc_id='cl-002'")
    conn.execute("UPDATE document_version SET family_id='fam-fs', academic_year='2025-26', issued_on='2025-09-01' WHERE doc_id='cl-152'")
    conn.execute("UPDATE document_version SET academic_year='2026-27' WHERE doc_id='cl-unk'")
    # 为对应行写入 pgvector 向量，确保 versions_for 走真实 _nearest_chunk 查找
    for cid, dim in [
        ("cl-002#tbl:4", 1), ("cl-152#tbl:4", 1),
        ("cl-002#tbl:11", 2), ("cl-152#tbl:11", 2),
    ]:
        conn.execute(
            "INSERT INTO embedding (chunk_id, model, vector) VALUES (%s, %s, %s::vector) ON CONFLICT DO NOTHING",
            (cid, settings.embedding_model, str(vec(dim))),
        )
    conn.commit()


# ---------- 1. 严格打字恢复判定（Codex A.5 #1）与三语模板 ----------

@pytest.mark.parametrize("text,slot,allowed,expected", [
    ("IG2I", "school", {"ENSCL", "ITEEM", "IG2I", "Master", "all"}, "IG2I"),
    ("IG2I 的", "school", {"ENSCL", "ITEEM", "IG2I", "Master", "all"}, "IG2I"),
    ("我是 ITEEM", "school", {"ENSCL", "ITEEM", "IG2I", "Master", "all"}, "ITEEM"),
    ("全部列出", "school", {"ENSCL", "ITEEM", "IG2I", "Master", "all"}, "all"),
    ("List all", "school", {"ENSCL", "ITEEM", "IG2I", "Master", "all"}, "all"),
    ("Tout afficher", "school", {"ENSCL", "ITEEM", "IG2I", "Master", "all"}, "all"),
    ("2025-26", "academic_year", {"2025-26", "2026-27", "all"}, "2025-26"),
    # 反例：问句、带新事项、多个值、不在允许选项中 → 一律返回 None（取消旧追问）
    ("IG2I 在 Lens 的地址是什么？", "school", {"ENSCL", "ITEEM", "IG2I", "Master", "all"}, None),
    ("学校有几个研究实验室？", "school", {"ENSCL", "ITEEM", "IG2I", "Master", "all"}, None),
    ("IG2I 什么时候结束", "school", {"ENSCL", "ITEEM", "IG2I", "Master", "all"}, None),
    ("ITEEM 和 IG2I", "school", {"ENSCL", "ITEEM", "IG2I", "Master", "all"}, None),
    ("EC-Lille", "school", {"ENSCL", "ITEEM", "IG2I", "Master", "all"}, None),
    ("IG2I Lens", "school", {"ENSCL", "ITEEM", "IG2I", "Master", "all"}, None),
])
def test_parse_typed_clarify_reply_strict_single_option(text, slot, allowed, expected):
    assert parse_typed_clarify_reply(text, slot, allowed) == expected


def test_trilingual_clarify_templates_and_no_nationality_slot():
    p_zh = build_clarify_payload("school", ["ENSCL", "ITEEM", "IG2I", "Master"], "zh")
    p_en = build_clarify_payload("school", ["ENSCL", "ITEEM", "IG2I", "Master"], "en")
    p_fr = build_clarify_payload("school", ["ENSCL", "ITEEM", "IG2I", "Master"], "fr")
    assert [o["value"] for o in p_zh["options"]] == ["ENSCL", "ITEEM", "IG2I", "Master", "all"]
    assert p_zh["options"][-1]["label"] == "全部列出"
    assert p_en["options"][-1]["label"] == "List all"
    assert p_fr["options"][-1]["label"] == "Tout afficher"
    assert p_zh["options"][3]["label"] == "硕士项目"
    # 第一版不新增国籍槽位（Codex A.5 #4）
    assert "nationality" not in SLOT_NAMES
    assert extract_slots("我不是欧盟的，刚到法国医保要怎么办？").values == {}


# ---------- 2. 表格分组行回查、学年/学期过滤、3 年级边界与 EC-Lille 缺值（真实 SQL 临时库） ----------

def test_temp_db_t_rule_semester_filtering_unknown_group_and_ec_lille(test_db):  # noqa: F811
    _seed_fact_sheet_db(test_db)

    assert detect_grouping_semester(FS_26_CHUNKS[0][1]) == "autumn"
    assert detect_grouping_semester(FS_25_CHUNKS[0][1]) == "autumn"
    assert detect_grouping_semester(FS_26_CHUNKS[3][1]) == "spring"
    assert detect_grouping_semester(FS_26_CHUNKS[2][1]) is None

    h_aut_start = _make_hit("cl-002", "cl-002#tbl", 4, FS_26_CHUNKS[2][1], version="2026-27")
    h_spr_start = _make_hit("cl-002", "cl-002#tbl", 11, FS_26_CHUNKS[5][1], version="2026-27")
    h_spr_end = _make_hit("cl-002", "cl-002#tbl", 12, FS_26_CHUNKS[6][1], version="2026-27")
    h_unk_start = _make_hit(
        "cl-unk", "cl-unk#tbl", 1,
        f"{FS_26_PREFIX} École Centrale de Lille: Start of the semester | ENSCL: Date A | ITEEM: Date B | IG2I: Date C | Master’s programmes: Date D",
        version="2026-27",
    )

    # 1) mt-10 t=1：已知秋季学期，即使检索里同时有春季 9 值行 + 未知分组 4 值行，分组回查过滤后只留秋季 1 值 → 不暂停！
    d_aut = evaluate_gate(
        test_db, [h_aut_start, h_spr_start, h_unk_start],
        standalone="交换生秋季学期什么时候开学？",
        lang="zh",
        slots_used={"semester": {"value": "autumn", "source": "question", "turn": 1}},
        as_of=AS_OF, include_private=False,
    )
    assert d_aut.clarify_payload is None
    assert d_aut.row_semesters["cl-002#tbl:4"] == "autumn"
    assert d_aut.row_semesters["cl-002#tbl:11"] == "spring"
    assert d_aut.row_semesters["cl-unk#tbl:1"] is None

    # 2) mt-10 t=2：换成春季学期 → 仅统计春季行（9 个不同日期 across 4 项目）→ 触发 T 规则暂停，选项不含 EC-Lille！
    d_spr = evaluate_gate(
        test_db, [h_aut_start, h_spr_start],
        standalone="交换生春季学期什么时候开学？",
        lang="zh",
        slots_used={"semester": {"value": "spring", "source": "question", "turn": 2}},
        as_of=AS_OF, include_private=False,
    )
    assert d_spr.triggered_rule == "T" and d_spr.clarify_payload is not None
    assert d_spr.clarify_payload["slot"] == "school"
    opts_vals = [o["value"] for o in d_spr.clarify_payload["options"]]
    assert opts_vals == ["ENSCL", "ITEEM", "IG2I", "Master", "all"]
    assert "EC-Lille" not in opts_vals

    # 3) mt-02 t=2（Codex A.5 #3）：已知学院 IG2I，仅剩 3 个年级 → 直接分别列出，不暂停，并记录边界！
    d_ig2i = evaluate_gate(
        test_db, [h_spr_end],
        standalone="IG2I 交换生春季学期什么时候结束？",
        lang="zh",
        slots_used={
            "school": {"value": "IG2I", "source": "question", "turn": 2},
            "semester": {"value": "spring", "source": "question", "turn": 1},
        },
        as_of=AS_OF, include_private=False,
    )
    assert d_ig2i.clarify_payload is None
    assert d_ig2i.boundary_note == "known_school_3_years_listed"
    assert any("3 个年级" in n for n in d_ig2i.extra_notes)

    # 4) mt-11：提名截止所有学院取值相同（秋季 04-15，春季 10-15）→ 不按学院追问
    h_nom_aut = _make_hit("cl-002", "cl-002#tbl", 1, FS_26_CHUNKS[1][1], version="2026-27")
    h_nom_spr = _make_hit("cl-002", "cl-002#tbl", 8, FS_26_CHUNKS[4][1], version="2026-27")
    d_nom = evaluate_gate(
        test_db, [h_nom_aut, h_nom_spr],
        standalone="When is the nomination deadline for exchange students?",
        lang="en", slots_used={}, as_of=AS_OF, include_private=False,
    )
    assert d_nom.clarify_payload is None

    # 5) Codex A.5 #5：用户问 EC-Lille 日期 → 不暂停，附带资料不足说明，禁止套用其他学院日期
    d_ec = evaluate_gate(
        test_db, [h_spr_start],
        standalone="EC-Lille 春季学期什么时候开学？",
        lang="zh",
        slots_used={
            "school": {"value": "EC-Lille", "source": "question", "turn": 1},
            "semester": {"value": "spring", "source": "question", "turn": 1},
        },
        as_of=AS_OF, include_private=False,
    )
    assert d_ec.clarify_payload is None
    assert any("未收录" in n and "EC-Lille" in n for n in d_ec.extra_notes)


def test_corrected_fact_sheet_row_format_includes_ec_lille_and_keeps_columns():
    """修正列序后的新行格式：五个项目列按位置解析，EC-Lille 可选且不再误报未收录。"""
    row = (
        "列1: Start of the semester | École Centrale de Lille: Feb 15, 2027 (Year 1 & 2) Mar 30, 2027 (Year 3) | "
        "ENSCL: Feb 8, 2027 (Year 1) Jan 13, 2027 (Year 2) Mar 1, 2027 (Year 3) | "
        "ITEEM: Jan 25, 2027 (Year 3) Feb 3, 2027 (Year 4) Feb 8, 2027 (Year 5) | "
        "IG2I: Feb 1, 2027 (Year 3, 4 & 5) | Master’s programmes: Feb 2027"
    )
    h_new = _make_hit(
        "cl-002", "cl-002#newtbl", 11,
        f"[Fact Sheet 2026-27 › Tableau : 列1 / École Centrale de Lille / ENSCL / ITEEM / IG2I / Master’s programmes]\n"
        f"SPRING SEMESTER\n{row}",
        version="2026-27",
    )
    d = evaluate_gate(
        None, [h_new],
        standalone="交换生春季学期什么时候开学？",
        lang="zh",
        slots_used={"semester": {"value": "spring", "source": "question", "turn": 1}},
        as_of=AS_OF, include_private=False,
    )
    assert d.triggered_rule == "T" and d.clarify_payload is not None
    assert [o["value"] for o in d.clarify_payload["options"]] == ["EC-Lille", "ENSCL", "ITEEM", "IG2I", "Master", "all"]

    d_ec = evaluate_gate(
        None, [h_new],
        standalone="EC-Lille 春季学期什么时候开学？",
        lang="zh",
        slots_used={"school": {"value": "EC-Lille", "source": "question", "turn": 1},
                    "semester": {"value": "spring", "source": "question", "turn": 1}},
        as_of=AS_OF, include_private=False,
    )
    assert d_ec.clarify_payload is None
    assert any("EC-Lille" in n and "未收录" not in n for n in d_ec.extra_notes)


def test_c_rule_two_campuses_answers_both_without_pausing():
    h90 = _make_hit("cl-090", "cl-090#h1", 0, "[Emergency Villeneuve] Call 333 or 03 20 33 53 53.")
    h91 = _make_hit("cl-091", "cl-091#h1", 0, "[Emergency Lens] Call 15 (SAMU) then 10 or 03 21 74 85 85.")
    d = evaluate_gate(
        None, [h90, h91],
        standalone="校园里有人受伤该打什么电话？",
        lang="zh", slots_used={}, as_of=AS_OF, include_private=False,
    )
    assert d.clarify_payload is None and d.triggered_rule == "C"
    assert any("Villeneuve" in n and "Lens" in n for n in d.extra_notes)


# ---------- 3. 端到端临时库集成：V 规则并行批次优先、学年 versions_for、打字恢复、换题取消、单题最多追问一次 ----------

def test_temp_db_m3_end_to_end_parallel_v_priority_and_fact_sheet_flow(test_db, monkeypatch):  # noqa: F811
    _seed_fact_sheet_db(test_db)

    # 构造一个并行批次文档族（v-par-26 & v-par-27 在 AS_OF 下并行有效，且同时带多学院表格验证 V 优先于 T）
    test_db.execute(
        "INSERT INTO document_family (family_id, title, doc_kind) VALUES (%s, %s, 'regulation') ON CONFLICT DO NOTHING",
        ("fam-par", "Parallel Cohort Rules"),
    )
    for did, ay, text in [
        ("v-par-26", "2026-27", "[Cohort 2026-27] Rules for 2026-27 cohort: deadline May 10, 2027."),
        ("v-par-27", "2027-28", "[Cohort 2027-28] Rules for 2027-28 cohort: deadline May 20, 2028."),
    ]:
        rec = DocRecord(did, f"Cohort {ay}", "pdf", "en", "public", Path("x"),
                        f"https://centralelille.fr/{did}", "", "", local_path=f"raw/{did}.pdf", sha256=did.ljust(64, "0"))
        sec = Section(f"{did}#h1", did, None, 1, "heading", "Deadline", [f"Cohort {ay}", "Deadline"])
        write_document(test_db, rec, [sec], [Chunk(f"{did}#h1:0", f"{did}#h1", 0, text, "en", len(text))])
        test_db.execute(
            "UPDATE document_version SET family_id='fam-par', academic_year=%s, validity='active', checked_at='2026-12-01' WHERE doc_id=%s",
            (ay, did),
        )
        test_db.execute(
            "INSERT INTO embedding (chunk_id, model, vector) VALUES (%s, %s, %s::vector) ON CONFLICT DO NOTHING",
            (f"{did}#h1:0", settings.embedding_model, str(vec(0))),
        )
    test_db.commit()

    idx = build_index(test_db, include_private=False)

    @contextmanager
    def fake_connect():
        yield test_db

    monkeypatch.setattr(settings, "deepseek_api_key", "test-key")
    monkeypatch.setattr(settings, "include_private", False)
    monkeypatch.setattr(settings, "version_rules", False)   # 确认不依赖 VERSION_RULES
    monkeypatch.setattr(main, "connect", fake_connect)
    monkeypatch.setattr(main, "get_index", lambda: idx)
    monkeypatch.setattr(main, "has_embeddings", lambda conn: True)
    monkeypatch.setattr(main, "_index_epoch", 0)

    h_par = _make_hit("v-par-26", "v-par-26#h1", 0, "[Cohort 2026-27] Rules for 2026-27 cohort: deadline May 10, 2027.", version="2026-27")
    h_spr_26 = _make_hit("cl-002", "cl-002#tbl", 11, FS_26_CHUNKS[5][1], version="2026-27")
    h_aut_26 = _make_hit("cl-002", "cl-002#tbl", 4, FS_26_CHUNKS[2][1], version="2026-27")
    h_lens = _make_hit("cl-091", "cl-091#h1", 0, "[Lens] Address is 13 rue Jean Souvraz.")

    retrieve_calls: list[str] = []

    def fake_retrieve(conn, index, emb, model, q, *a, **kw):
        retrieve_calls.append(q)
        if "批次" in q or "cohort" in q.lower():
            # 同时放进并行文档与多学院表格，验证 V 规则优先于 T 规则
            return Result([h_par, h_spr_26], "bm25", Rewrite(q, [q], "none"))
        if "地址" in q:
            return Result([h_lens], "bm25", Rewrite(q, [q], "none"))
        if "秋季" in q:
            return Result([h_aut_26, h_spr_26], "bm25", Rewrite(q, [q], "none"))
        return Result([h_spr_26, h_aut_26], "bm25", Rewrite(q, [q], "none"))

    monkeypatch.setattr(run_mod, "retrieve", fake_retrieve)
    monkeypatch.setattr(run_mod, "retrieve_more", lambda *a, **kw: [])

    llm_prompts: list[str] = []

    def fake_llm(prompt, **kw):
        llm_prompts.append(prompt)
        return {"found": True, "answer": "Grounded answer [1].", "sufficiency": "full", "missing": []}

    monkeypatch.setattr(ans_mod, "chat_json", fake_llm)
    svc = ChatService()
    monkeypatch.setattr(main, "chat_service", svc)
    client = TestClient(main.app)

    # A. V 规则优先于 T 规则：并行批次暂停，0 次生成/追问模型调用；恢复选 2027-28 后调用 versions_for 补入 2027-28 段落，且不二次追问
    r_v = client.post("/chat", json={"message": "并行批次的截止日期是哪天？", "as_of": "2026-12-11", "enable_clarify": True}).json()
    assert r_v["status"] == "clarify" and r_v["triggered_rule"] == "V"
    assert r_v["clarify"]["slot"] == "academic_year"
    assert [o["value"] for o in r_v["clarify"]["options"]] == ["2026-27", "2027-28", "all"]
    assert r_v["calls"]["clarify"] == 0 and r_v["calls"]["generate"] == 0
    assert len(llm_prompts) == 0

    rv_res = client.post(
        "/chat",
        json={"session_id": r_v["session_id"], "pending_id": r_v["pending_id"], "clarify_choice": "2027-28"},
    ).json()
    assert rv_res["status"] == "completed"
    assert rv_res["calls"]["rewrite"] == 0 and rv_res["calls"]["clarify"] == 0 and rv_res["calls"]["generate"] == 1
    assert rv_res["slots"]["academic_year"] == {"value": "2027-28", "source": "clarify", "turn": 1}
    assert "May 20, 2028" in llm_prompts[-1]   # versions_for 补入了 2027-28 段落
    assert svc.checkpoint_stats() == {"threads": 0, "checkpoints": 0, "writes": 0, "blobs": 0}

    # B. mt-09 打字简短回复恢复（"IG2I 的"）：携带当前 pending_id 正常恢复，不重新检索，0 次追问/改写调用
    r_t = client.post("/chat", json={"message": "交换生春季学期什么时候开学？", "as_of": "2026-12-11", "enable_clarify": True}).json()
    assert r_t["status"] == "clarify" and r_t["triggered_rule"] == "T"
    ret_before = len(retrieve_calls)
    r_typed = client.post(
        "/chat",
        json={
            "message": "IG2I 的",
            "session_id": r_t["session_id"],
            "pending_id": r_t["pending_id"],
            "enable_clarify": True,
        },
    ).json()
    assert r_typed["status"] == "completed"
    assert len(retrieve_calls) == ret_before    # 恢复不重新检索
    assert r_typed["calls"]["rewrite"] == 0 and r_typed["calls"]["clarify"] == 0 and r_typed["calls"]["generate"] == 1
    assert r_typed["slots"]["school"] == {"value": "IG2I", "source": "clarify", "turn": 1}
    assert svc.checkpoint_stats() == {"threads": 0, "checkpoints": 0, "writes": 0, "blobs": 0}

    # C. mt-13 等待追问时发含选项值的完整新问题（即便前端带当前 pending_id）→ 必须取消旧追问，回答新问题
    r_p13 = client.post("/chat", json={"message": "交换生春季学期什么时候开学？", "as_of": "2026-12-11", "enable_clarify": True}).json()
    assert r_p13["status"] == "clarify"
    r_cancel = client.post(
        "/chat",
        json={
            "message": "IG2I 在 Lens 的地址是什么？",
            "session_id": r_p13["session_id"],
            "pending_id": r_p13["pending_id"],
            "enable_clarify": True,
        },
    ).json()
    assert r_cancel["status"] == "completed" and r_cancel["cancelled_pending"] is True
    assert "13 rue Jean Souvraz" in llm_prompts[-1]
    assert svc.checkpoint_stats() == {"threads": 0, "checkpoints": 0, "writes": 0, "blobs": 0}

    # D. mt-17：2025-26 学年秋季开学，versions_for 补入 cl-152（2025-26 秋季各学院日期不同）→ 触发 T 追问！
    r_17 = client.post(
        "/chat",
        json={"message": "2025-26 学年秋季学期交换生什么时候开学？", "as_of": "2026-12-11", "enable_clarify": True},
    ).json()
    assert r_17["status"] == "clarify" and r_17["triggered_rule"] == "T"
    assert r_17["clarify"]["slot"] == "school"

    # E. mt-16 t=3：询问资料里没有的 2027-28 学年 → 不误触发追问，且在提示里附带资料不足版本说明
    r_16 = client.post(
        "/chat",
        json={"message": "2027-28 学年春季学期交换生什么时候开学？", "as_of": "2026-12-11", "enable_clarify": True},
    ).json()
    assert r_16["status"] == "completed"
    assert "2027-28" in llm_prompts[-1] and "资料不足" in llm_prompts[-1]


# ---------- 4. M3 复核回归：P0 打字恢复 pending_id 统一校验 & P1 表格事项过滤 ----------

@pytest.mark.parametrize("query,expected", [
    ("交换生春季学期的提名截止是哪天？", {"nomination"}),
    ("When is the nomination deadline for exchange students?", {"nomination"}),
    ("交换生春季学期的申请截止时间是什么？", {"application"}),
    ("Quelle est la date limite de candidature ?", {"application"}),
    ("交换生春季学期什么时候开学？", {"start"}),
    ("Quand commence le semestre de printemps ?", {"start"}),
    ("IG2I 交换生春季学期什么时候结束？", {"end"}),
    ("When does the examination period take place?", {"exam"}),
    ("交换生春季学期有什么需要注意的？", set()),
])
def test_detect_asked_table_items_trilingual(query, expected):
    assert detect_asked_table_items(query) == expected


@pytest.mark.parametrize("label,expected", [
    ("Nomination deadline", "nomination"),
    ("Application deadline", "application"),
    ("Confirmation to students", "confirmation"),
    ("Start of the semester", "start"),
    ("End of the semester", "end"),
    ("Examination period", "exam"),
    ("General remarks", None),
])
def test_detect_row_table_item(label, expected):
    assert detect_row_table_item(label) == expected


def test_temp_db_p1_table_topic_filtering_both_orders(test_db):  # noqa: F811
    """P1 回归：同批次检索同时包含春季提名截止行和春季开学行，且无论顺序如何：
    - 问提名截止 → 不追问；
    - 问开学时间 → 触发 T 规则追问学院；
    - 问无法可靠判断事项的泛问题 → 不凭无关行强行追问。
    """
    _seed_fact_sheet_db(test_db)
    h_nom_spr = _make_hit("cl-002", "cl-002#tbl", 8, FS_26_CHUNKS[4][1], version="2026-27")
    h_spr_start = _make_hit("cl-002", "cl-002#tbl", 11, FS_26_CHUNKS[5][1], version="2026-27")
    spr_slot = {"semester": {"value": "spring", "source": "question", "turn": 1}}

    for hits_order in ([h_nom_spr, h_spr_start], [h_spr_start, h_nom_spr]):
        # 1) 问提名截止 → 只比较提名截止行（全为 Oct 15, 2026）→ 不追问
        d_nom = evaluate_gate(
            test_db, hits_order,
            standalone="交换生春季学期的提名截止是哪天？",
            lang="zh", slots_used=spr_slot, as_of=AS_OF, include_private=False,
        )
        assert d_nom.clarify_payload is None

        # 2) 问开学 → 只比较开学行（9 种取值）→ 触发 T 规则追问学院
        d_start = evaluate_gate(
            test_db, hits_order,
            standalone="交换生春季学期什么时候开学？",
            lang="zh", slots_used=spr_slot, as_of=AS_OF, include_private=False,
        )
        assert d_start.triggered_rule == "T" and d_start.clarify_payload is not None
        assert d_start.clarify_payload["slot"] == "school"

        # 3) 无法可靠判断具体事项 → 不凭无关行强行追问
        d_vague = evaluate_gate(
            test_db, hits_order,
            standalone="交换生春季学期有什么需要注意的？",
            lang="zh", slots_used=spr_slot, as_of=AS_OF, include_private=False,
        )
        assert d_vague.clarify_payload is None


def test_p0_typed_resume_requires_valid_pending_id_and_preserves_pending(test_db, monkeypatch):  # noqa: F811
    """P0 回归（复现 Codex 反例）：
    春季暂停(pid_spring) → 换秋季暂停(pid_autumn) →
    1) message="ITEEM" + 旧 pid_spring → 409，0 次生成，保留秋季追问；
    2) message="ITEEM" 缺 pending_id → 409，0 次生成，保留秋季追问；
    3) message="EC-Lille"（非法选项）+ 正确 pid_autumn → 400，0 次生成，保留秋季追问；
    4) message="EC-Lille" + 旧 pid_spring → 409，0 次生成，保留秋季追问；
    5) message="ITEEM" + 正确 pid_autumn → 200 合法恢复，不重新检索，仅 1 次生成；
    6) 恢复完成后再发 message="ITEEM" + 已失效 pid_autumn → 409，0 次生成；
    7) 索引更新后发 message="ITEEM" + 对应 pending_id → 409 并清理旧线程，0 次生成。
    """
    _seed_fact_sheet_db(test_db)
    idx = build_index(test_db, include_private=False)

    @contextmanager
    def fake_connect():
        yield test_db

    monkeypatch.setattr(settings, "deepseek_api_key", "test-key")
    monkeypatch.setattr(settings, "include_private", False)
    monkeypatch.setattr(settings, "version_rules", False)
    monkeypatch.setattr(main, "connect", fake_connect)
    monkeypatch.setattr(main, "get_index", lambda: idx)
    monkeypatch.setattr(main, "has_embeddings", lambda conn: True)
    monkeypatch.setattr(main, "_index_epoch", 0)

    h_spr_26 = _make_hit("cl-002", "cl-002#tbl", 11, FS_26_CHUNKS[5][1], version="2026-27")
    h_aut_25 = _make_hit("cl-152", "cl-152#tbl", 4, FS_25_CHUNKS[1][1], version="2025-26")

    retrieve_calls: list[str] = []

    def fake_retrieve(conn, index, emb, model, q, *a, **kw):
        retrieve_calls.append(q)
        if "2025-26" in q or "秋季" in q:
            return Result([h_aut_25], "bm25", Rewrite(q, [q], "none"))
        return Result([h_spr_26], "bm25", Rewrite(q, [q], "none"))

    monkeypatch.setattr(run_mod, "retrieve", fake_retrieve)
    monkeypatch.setattr(run_mod, "retrieve_more", lambda *a, **kw: [])

    gen_prompts: list[str] = []

    def fake_llm(prompt, **kw):
        gen_prompts.append(prompt)
        return {"found": True, "answer": "Grounded answer [1].", "sufficiency": "full", "missing": []}

    monkeypatch.setattr(ans_mod, "chat_json", fake_llm)
    svc = ChatService()
    monkeypatch.setattr(main, "chat_service", svc)
    client = TestClient(main.app)

    # 1) 春季问题触发第一次暂停
    r1 = client.post("/chat", json={"message": "交换生春季学期什么时候开学？", "as_of": "2026-12-11", "enable_clarify": True})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["status"] == "clarify"
    sid = d1["session_id"]
    pid_spring = d1["pending_id"]

    # 2) 用户换成 2025-26 秋季问题，取消春季暂停并触发新的秋季暂停
    r2 = client.post(
        "/chat",
        json={"session_id": sid, "message": "2025-26 学年秋季学期交换生什么时候开学？", "as_of": "2026-12-11", "enable_clarify": True},
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["status"] == "clarify" and d2["cancelled_pending"] is True
    pid_autumn = d2["pending_id"]
    assert pid_autumn != pid_spring
    assert len(gen_prompts) == 0

    # 3) Codex 复现：发 message="ITEEM" + 旧 pid_spring → 必须 409，0 次生成，保留 pid_autumn
    r_stale = client.post(
        "/chat",
        json={"session_id": sid, "pending_id": pid_spring, "message": "ITEEM", "enable_clarify": True},
    )
    assert r_stale.status_code == 409
    assert len(gen_prompts) == 0
    snap = svc.store.get_snapshot("pub", sid)
    assert snap is not None and snap.pending is not None and snap.pending.pending_id == pid_autumn

    # 4) 发 message="ITEEM" 缺失 pending_id → 必须 409，0 次生成，保留 pid_autumn
    r_missing = client.post(
        "/chat",
        json={"session_id": sid, "message": "ITEEM", "enable_clarify": True},
    )
    assert r_missing.status_code == 409
    assert len(gen_prompts) == 0
    assert svc.store.get_snapshot("pub", sid).pending.pending_id == pid_autumn  # type: ignore[union-attr]

    # 5) 发非法选项 "EC-Lille" + 错配 pid_spring → 409，0 次生成，保留 pid_autumn
    r_bad_stale = client.post(
        "/chat",
        json={"session_id": sid, "pending_id": pid_spring, "message": "EC-Lille", "enable_clarify": True},
    )
    assert r_bad_stale.status_code == 409
    assert len(gen_prompts) == 0

    # 6) 发非法选项 "EC-Lille" + 正确 pid_autumn → 400，0 次生成，保留 pid_autumn
    r_invalid = client.post(
        "/chat",
        json={"session_id": sid, "pending_id": pid_autumn, "message": "EC-Lille", "enable_clarify": True},
    )
    assert r_invalid.status_code == 400
    assert len(gen_prompts) == 0
    assert svc.store.get_snapshot("pub", sid).pending.pending_id == pid_autumn  # type: ignore[union-attr]

    # 7) 发 message="ITEEM" + 正确 pid_autumn → 200 合法恢复秋季问题，不重新检索，仅 1 次生成
    ret_before = len(retrieve_calls)
    r_ok = client.post(
        "/chat",
        json={"session_id": sid, "pending_id": pid_autumn, "message": "ITEEM", "enable_clarify": True},
    )
    assert r_ok.status_code == 200
    d_ok = r_ok.json()
    assert d_ok["status"] == "completed"
    assert len(retrieve_calls) == ret_before
    assert len(gen_prompts) == 1
    assert "2025-26" in d_ok["standalone"] and "ITEEM" in gen_prompts[0]
    assert d_ok["slots"]["school"] == {"value": "ITEEM", "source": "clarify", "turn": 1}
    assert svc.checkpoint_stats() == {"threads": 0, "checkpoints": 0, "writes": 0, "blobs": 0}

    # 8) 追问已消耗后再带旧 pid_autumn 发 "ITEEM" → 409，不误当新问题触发生成
    r_consumed = client.post(
        "/chat",
        json={"session_id": sid, "pending_id": pid_autumn, "message": "ITEEM", "enable_clarify": True},
    )
    assert r_consumed.status_code == 409
    assert len(gen_prompts) == 1

    # 9) 索引刷新后带匹配 pending_id 发打字恢复 → 409 并清理旧线程，0 次生成
    r3 = client.post(
        "/chat",
        json={"message": "交换生春季学期什么时候开学？", "as_of": "2026-12-11", "enable_clarify": True},
    ).json()
    assert r3["status"] == "clarify"
    monkeypatch.setattr(main, "_index_epoch", 1)
    r_epoch = client.post(
        "/chat",
        json={"session_id": r3["session_id"], "pending_id": r3["pending_id"], "message": "ITEEM", "enable_clarify": True},
    )
    assert r_epoch.status_code == 409
    assert len(gen_prompts) == 1
    assert svc.checkpoint_stats() == {"threads": 0, "checkpoints": 0, "writes": 0, "blobs": 0}
    assert is_full_new_question("IG2I 在 Lens 的地址是什么？") is True
    assert is_full_new_question("ITEEM") is False


def test_temp_db_p1_row_semester_mapping_in_generation_prompt_direct_and_resumed(test_db, monkeypatch):  # noqa: F811
    """P1 回归：验证真正传入生成模型的 prompt 明确包含具体资料行 [i] 与学期的对应关系：
    1) 春秋同一事项、不同日期 + 未知学期行，交换检索顺序后，直接回答的 prompt 编号与学期始终一一对应；
    2) 触发追问暂停并恢复后，交换检索顺序，恢复生成时的 prompt 编号与学期同样一一对应；
    3) 原始资料正文、引用编号和返回的 sources 保持原样不变；未确认学期的资料行保持未知；
    4) 合并多行单条命中与 G1 补检索重排（generate_2）下，[i] 对应关系依然准确不漂移。
    """
    _seed_fact_sheet_db(test_db)
    idx = build_index(test_db, include_private=False)

    @contextmanager
    def fake_connect():
        yield test_db

    monkeypatch.setattr(settings, "deepseek_api_key", "test-key")
    monkeypatch.setattr(settings, "include_private", False)
    monkeypatch.setattr(settings, "version_rules", False)
    monkeypatch.setattr(main, "connect", fake_connect)
    monkeypatch.setattr(main, "get_index", lambda: idx)
    monkeypatch.setattr(main, "has_embeddings", lambda conn: True)
    monkeypatch.setattr(main, "_index_epoch", 0)

    h_aut_nom = _make_hit("cl-002", "cl-002#tbl", 1, FS_26_CHUNKS[1][1], version="2026-27")
    h_spr_nom = _make_hit("cl-002", "cl-002#tbl", 8, FS_26_CHUNKS[4][1], version="2026-27")
    h_aut_start = _make_hit("cl-002", "cl-002#tbl", 4, FS_26_CHUNKS[2][1], version="2026-27")
    h_spr_start = _make_hit("cl-002", "cl-002#tbl", 11, FS_26_CHUNKS[5][1], version="2026-27")
    h_unk = _make_hit(
        "cl-unk", "cl-unk#tbl", 1,
        f"{FS_26_PREFIX} École Centrale de Lille: Start of the semester | ENSCL: Date A | ITEEM: Date B | IG2I: Date C | Master’s programmes: Date D",
        version="2026-27",
    )
    h_extra = _make_hit("cl-091", "cl-091#h1", 0, "[Lens] Extra campus note.")

    current_hits: list[Hit] = []
    more_hits: list[Hit] = []

    def fake_retrieve(conn, index, emb, model, q, *a, **kw):
        return Result(list(current_hits), "bm25", Rewrite(q, [q], "none"))

    monkeypatch.setattr(run_mod, "retrieve", fake_retrieve)
    monkeypatch.setattr(run_mod, "retrieve_more", lambda *a, **kw: list(more_hits))

    captured_prompts: list[str] = []
    llm_mode = {"retry_once": False}

    def fake_llm(prompt, **kw):
        captured_prompts.append(prompt)
        if llm_mode["retry_once"] and len(captured_prompts) == 1:
            return {
                "found": True,
                "answer": "仅看到一条日期 [2]。",
                "sufficiency": "partial",
                "missing": ["补充信息"],
                "missing_queries": ["extra campus note"],
            }
        return {"found": True, "answer": "已核对春秋学期日期 [1][2]。", "sufficiency": "full", "missing": []}

    monkeypatch.setattr(ans_mod, "chat_json", fake_llm)
    svc = ChatService()
    monkeypatch.setattr(main, "chat_service", svc)
    client = TestClient(main.app)

    def _note_line(prompt: str, idx_num: int) -> str:
        note_sec = prompt.split("【补充说明", 1)[1]
        for line in note_sec.splitlines():
            if line.startswith(f"- 资料 [{idx_num}]"):
                return line
        raise AssertionError(f"未在补充说明中找到资料 [{idx_num}] 的对应行:\n{note_sec}")

    # 1) 直接回答：春秋同一事项（Nomination deadline，April 15 vs October 15）+ 未知学期行，交换顺序两次均准确
    for hits_order, exp1, exp2 in (
        ([h_spr_nom, h_aut_nom, h_unk], ("cl-002#tbl:8", "SPRING SEMESTER（春季学期）"), ("cl-002#tbl:1", "AUTUMN SEMESTER（秋季学期）")),
        ([h_aut_nom, h_spr_nom, h_unk], ("cl-002#tbl:1", "AUTUMN SEMESTER（秋季学期）"), ("cl-002#tbl:8", "SPRING SEMESTER（春季学期）")),
    ):
        current_hits[:] = hits_order
        captured_prompts.clear()
        resp = client.post(
            "/chat",
            json={"message": "交换生的提名截止日期是哪天？", "as_of": "2026-12-11", "enable_clarify": True},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "completed"
        assert len(captured_prompts) == 1
        p = captured_prompts[0]
        # 原始资料正文与编号顺序保持原样
        assert hits_order[0].text in p.split("【补充说明", 1)[0]
        assert data["sources"][0]["text"] == hits_order[0].text
        assert data["sources"][1]["text"] == hits_order[1].text
        # 补充说明中的 [1]、[2]、[3] 精确对应每条资料行的学期；未知行保持未知
        l1, l2, l3 = _note_line(p, 1), _note_line(p, 2), _note_line(p, 3)
        assert exp1[0] in l1 and exp1[1] in l1
        assert exp2[0] in l2 and exp2[1] in l2
        assert "cl-unk#tbl:1" in l3 and "学期未确认（未知）" in l3
        assert "AUTUMN" not in l3 and "SPRING" not in l3

    # 2) 追问暂停并恢复后的回答：春秋同一事项（Start of the semester）+ 未知学期行，交换顺序两次均准确
    for hits_order, exp1, exp2 in (
        ([h_spr_start, h_aut_start, h_unk], ("cl-002#tbl:11", "SPRING SEMESTER（春季学期）"), ("cl-002#tbl:4", "AUTUMN SEMESTER（秋季学期）")),
        ([h_aut_start, h_spr_start, h_unk], ("cl-002#tbl:4", "AUTUMN SEMESTER（秋季学期）"), ("cl-002#tbl:11", "SPRING SEMESTER（春季学期）")),
    ):
        current_hits[:] = hits_order
        captured_prompts.clear()
        r_pause = client.post(
            "/chat",
            json={"message": "交换生春季学期什么时候开学？", "as_of": "2026-12-11", "enable_clarify": True},
        ).json()
        assert r_pause["status"] == "clarify" and len(captured_prompts) == 0

        r_res = client.post(
            "/chat",
            json={"session_id": r_pause["session_id"], "pending_id": r_pause["pending_id"], "clarify_choice": "ITEEM"},
        ).json()
        assert r_res["status"] == "completed" and len(captured_prompts) == 1
        p = captured_prompts[0]
        l1, l2, l3 = _note_line(p, 1), _note_line(p, 2), _note_line(p, 3)
        assert exp1[0] in l1 and exp1[1] in l1
        assert exp2[0] in l2 and exp2[1] in l2
        assert "cl-unk#tbl:1" in l3 and "学期未确认（未知）" in l3
        assert "AUTUMN" not in l3 and "SPRING" not in l3

    # 3) 合并多块单条命中：同一 [1] 包含春秋两行时，分别标明两行的 chunk_id、日期片段与学期
    merged_hit = _make_hit("cl-002", "cl-002#tbl", 1, FS_26_CHUNKS[1][1] + "\n" + FS_26_CHUNKS[4][1], version="2026-27")
    merged_hit.chunk_ids = ["cl-002#tbl:1", "cl-002#tbl:8"]
    current_hits[:] = [merged_hit]
    captured_prompts.clear()
    r_merged = client.post(
        "/chat",
        json={"message": "交换生的提名截止日期是哪天？", "as_of": "2026-12-11", "enable_clarify": True},
    ).json()
    assert r_merged["status"] == "completed" and len(captured_prompts) == 1
    note_sec = captured_prompts[0].split("【补充说明", 1)[1]
    assert "资料 [1] 内行（cl-002#tbl:1" in note_sec and "April 15, 2026" in note_sec and "AUTUMN SEMESTER（秋季学期）" in note_sec
    assert "资料 [1] 内行（cl-002#tbl:8" in note_sec and "October 15, 2026" in note_sec and "SPRING SEMESTER（春季学期）" in note_sec

    # 4) G1 补检索重排（generate_2）：第 1 轮仅引用 [2]（秋季），第 2 轮 [2] 变成 [1] 后，编号对应自动同步不漂移
    current_hits[:] = [h_spr_nom, h_aut_nom]
    more_hits[:] = [h_extra]
    captured_prompts.clear()
    llm_mode["retry_once"] = True
    r_retry = client.post(
        "/chat",
        json={"message": "交换生的提名截止日期是哪天？", "as_of": "2026-12-11", "enable_clarify": True},
    ).json()
    assert r_retry["status"] == "completed" and len(captured_prompts) == 2
    assert "cl-002#tbl:8" in _note_line(captured_prompts[0], 1) and "SPRING" in _note_line(captured_prompts[0], 1)
    assert "cl-002#tbl:1" in _note_line(captured_prompts[0], 2) and "AUTUMN" in _note_line(captured_prompts[0], 2)
    # 第 2 轮 merged = [h_aut_nom, h_extra]，原本的 [2]（cl-002#tbl:1）成为新的 [1]
    g2_l1 = _note_line(captured_prompts[1], 1)
    assert "cl-002#tbl:1" in g2_l1 and "AUTUMN SEMESTER（秋季学期）" in g2_l1
    assert "资料 [2]" not in captured_prompts[1].split("【补充说明", 1)[1]

    # 5) Codex P1 复现：首轮只有秋季提名截止行，补检索新增春季提名截止行 → generate_2 两条行均有精确学期说明
    def fake_llm_keep_first(prompt, **kw):
        captured_prompts.append(prompt)
        if len(captured_prompts) == 1:
            return {
                "found": True,
                "answer": "仅看到一条信息 [1]。",
                "sufficiency": "partial",
                "missing": ["春季提名截止日期"],
                "missing_queries": ["spring nomination deadline"],
            }
        return {"found": True, "answer": "已核对全部提名截止日期 [1][2]。", "sufficiency": "full", "missing": []}

    monkeypatch.setattr(ans_mod, "chat_json", fake_llm_keep_first)
    current_hits[:] = [h_aut_nom]
    more_hits[:] = [h_spr_nom]
    captured_prompts.clear()
    r_add_tbl = client.post(
        "/chat",
        json={"message": "交换生的提名截止日期是哪天？", "as_of": "2026-12-11", "enable_clarify": True},
    ).json()
    assert r_add_tbl["status"] == "completed" and len(captured_prompts) == 2
    assert "cl-002#tbl:1" in _note_line(captured_prompts[0], 1) and "AUTUMN SEMESTER（秋季学期）" in _note_line(captured_prompts[0], 1)
    # generate_2：merged = [h_aut_nom, h_spr_nom]，原有秋季行与补检索新增春季行均有对应学期说明
    g2_aut = _note_line(captured_prompts[1], 1)
    g2_spr = _note_line(captured_prompts[1], 2)
    assert "cl-002#tbl:1" in g2_aut and "AUTUMN SEMESTER（秋季学期）" in g2_aut
    assert "cl-002#tbl:8" in g2_spr and "SPRING SEMESTER（春季学期）" in g2_spr

    # 6) 首轮完全没有表格行、补检索首次出现表格行（含春秋 + 未知学期行）→ generate_1 无表格说明，generate_2 完整补齐
    current_hits[:] = [h_extra]
    more_hits[:] = [h_spr_nom, h_aut_nom, h_unk]
    captured_prompts.clear()
    r_first_tbl = client.post(
        "/chat",
        json={"message": "交换生的提名截止日期是哪天？", "as_of": "2026-12-11", "enable_clarify": True},
    ).json()
    assert r_first_tbl["status"] == "completed" and len(captured_prompts) == 2
    assert "表格分组行与资料对应关系" not in captured_prompts[0]
    # generate_2：merged = [h_extra, h_spr_nom, h_aut_nom, h_unk] → 编号 [2]/[3]/[4] 精确对应春季/秋季/未知
    assert "资料 [1]" not in captured_prompts[1].split("【补充说明", 1)[1]
    l2 = _note_line(captured_prompts[1], 2)
    l3 = _note_line(captured_prompts[1], 3)
    l4 = _note_line(captured_prompts[1], 4)
    assert "cl-002#tbl:8" in l2 and "SPRING SEMESTER（春季学期）" in l2
    assert "cl-002#tbl:1" in l3 and "AUTUMN SEMESTER（秋季学期）" in l3
    assert "cl-unk#tbl:1" in l4 and "学期未确认（未知）" in l4
    assert "AUTUMN" not in l4 and "SPRING" not in l4
    assert format_row_semester_note([], {}) == ""


def test_temp_db_dev003_no_old_year_table_fallback_and_keeps_explicit_historical_year(test_db, monkeypatch):  # noqa: F811
    """E2 回归（dev-003 旧学年表格回退误追问）：
    1) as_of=2026-12-11（2026-27 学年），未指定学年，Hit #1 已命中 2026-27 非表格标准答案，
       Hit #4 混入旧学年 cl-152（2025-26 秋季多学院开学表）→ 不得回退到旧学年表格，不得误追问学院；
    2) 无数据库连接（conn=None）时，凭旧学年 version="2025-26" 同样不得误追问；
    3) 明确指定历史学年 2025-26 或 as_of 落在 2025-26 学年时，仍正常基于 cl-152 触发 T 追问；
    4) 无学年标注但 validity="archived" 的表格同样不得在未指定学年时误触发追问。
    """
    _seed_fact_sheet_db(test_db)
    h_cal_26 = _make_hit("cl-cal26", "cl-cal26#h1", 0, "[Calendar 2026-27] G1 autumn classes start on September 7, 2026.", version="2026-27")
    h_fill_2 = _make_hit("cl-fill2", "cl-fill2#h1", 0, "[Campus Guide] General campus orientation details.", version="2026-27")
    h_fill_3 = _make_hit("cl-fill3", "cl-fill3#h1", 0, "[Campus Guide] Welcome week schedule.", version="2026-27")
    h_aut_25 = _make_hit("cl-152", "cl-152#tbl", 4, FS_25_CHUNKS[1][1], version="2025-26")

    aut_slot = {"semester": {"value": "autumn", "source": "question", "turn": 1}}
    hits_with_old_tbl = [h_cal_26, h_fill_2, h_fill_3, h_aut_25]

    # 1) dev-003（连真实临时库）：当前学年无表格，Hit #4 为 2025-26 旧学年表格 → 绝不回退，不追问
    d_db = evaluate_gate(
        test_db, hits_with_old_tbl,
        standalone="G1 秋季学期哪天开始上课？",
        lang="zh", slots_used=aut_slot, as_of=AS_OF, include_private=False,
    )
    assert d_db.clarify_payload is None and d_db.triggered_rule is None

    # 2) 无数据库连接：仅凭 Hit.version="2025-26" 与 target_ay="2026-27" 不匹配 → 同样绝不回退
    h_aut_25_inline = _make_hit(
        "cl-152", "cl-152#tbl", 4,
        FS_25_CHUNKS[0][1] + "\n" + FS_25_CHUNKS[1][1],
        version="2025-26",
    )
    d_nodb = evaluate_gate(
        None, [h_cal_26, h_fill_2, h_fill_3, h_aut_25_inline],
        standalone="G1 秋季学期哪天开始上课？",
        lang="zh", slots_used=aut_slot, as_of=AS_OF, include_private=False,
    )
    assert d_nodb.clarify_payload is None and d_nodb.triggered_rule is None

    # 3a) 明确询问历史学年 2025-26 → 保留历史学年追问能力（触发 T 规则追问学院）
    d_hist_explicit = evaluate_gate(
        test_db, hits_with_old_tbl,
        standalone="2025-26 学年秋季学期交换生什么时候开学？",
        lang="zh",
        slots_used={
            "academic_year": {"value": "2025-26", "source": "question", "turn": 1},
            "semester": {"value": "autumn", "source": "question", "turn": 1},
        },
        as_of=AS_OF, include_private=False,
    )
    assert d_hist_explicit.triggered_rule == "T" and d_hist_explicit.clarify_payload is not None
    assert d_hist_explicit.clarify_payload["slot"] == "school"

    # 3b) 基准日 as_of 落在 2025-26 学年 → 2025-26 即为当前适用学年，正常触发 T 追问
    d_hist_asof = evaluate_gate(
        test_db, hits_with_old_tbl,
        standalone="交换生秋季学期什么时候开学？",
        lang="zh", slots_used=aut_slot, as_of=date(2025, 11, 1), include_private=False,
    )
    assert d_hist_asof.triggered_rule == "T" and d_hist_asof.clarify_payload is not None
    assert d_hist_asof.clarify_payload["slot"] == "school"

    # 4) 无学年标注但 validity="archived" 的表格 → 未指定学年时不误触发追问
    h_arch = _make_hit("cl-arch", "cl-arch#tbl", 4, FS_25_CHUNKS[0][1] + "\n" + FS_25_CHUNKS[1][1], version=None)
    h_arch.validity = "archived"
    d_arch = evaluate_gate(
        None, [h_cal_26, h_arch],
        standalone="G1 秋季学期哪天开始上课？",
        lang="zh", slots_used=aut_slot, as_of=AS_OF, include_private=False,
    )
    assert d_arch.clarify_payload is None and d_arch.triggered_rule is None

    # 5) 端到端 /chat 验证：dev-003 启用主动追问直接作答，不误暂停
    idx = build_index(test_db, include_private=False)

    @contextmanager
    def fake_connect():
        yield test_db

    monkeypatch.setattr(settings, "deepseek_api_key", "test-key")
    monkeypatch.setattr(settings, "include_private", False)
    monkeypatch.setattr(settings, "version_rules", False)
    monkeypatch.setattr(main, "connect", fake_connect)
    monkeypatch.setattr(main, "get_index", lambda: idx)
    monkeypatch.setattr(main, "has_embeddings", lambda conn: True)
    monkeypatch.setattr(main, "_index_epoch", 0)
    monkeypatch.setattr(run_mod, "retrieve", lambda *a, **kw: Result(list(hits_with_old_tbl), "bm25", Rewrite("G1 秋季学期哪天开始上课？", ["G1 秋季学期哪天开始上课？"], "none")))
    monkeypatch.setattr(run_mod, "retrieve_more", lambda *a, **kw: [])
    monkeypatch.setattr(ans_mod, "chat_json", lambda prompt, **kw: {"found": True, "answer": "G1 秋季学期于 2026 年 9 月 7 日开始上课 [1]。", "sufficiency": "full", "missing": []})
    svc = ChatService()
    monkeypatch.setattr(main, "chat_service", svc)
    client = TestClient(main.app)

    resp = client.post(
        "/chat",
        json={"message": "G1 秋季学期哪天开始上课？", "as_of": "2026-12-11", "enable_clarify": True},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "completed"
    assert body["triggered_rule"] is None
    assert body["calls"]["clarify"] == 0 and body["calls"]["generate"] == 1
    assert "2026 年 9 月 7 日" in body["answer"]
