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
    detect_grouping_semester,
    evaluate_gate,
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

    # B. mt-09 打字简短回复恢复（"IG2I 的"）：不重新检索，0 次追问/改写调用
    r_t = client.post("/chat", json={"message": "交换生春季学期什么时候开学？", "as_of": "2026-12-11", "enable_clarify": True}).json()
    assert r_t["status"] == "clarify" and r_t["triggered_rule"] == "T"
    ret_before = len(retrieve_calls)
    r_typed = client.post("/chat", json={"message": "IG2I 的", "session_id": r_t["session_id"], "enable_clarify": True}).json()
    assert r_typed["status"] == "completed"
    assert len(retrieve_calls) == ret_before    # 恢复不重新检索
    assert r_typed["calls"]["rewrite"] == 0 and r_typed["calls"]["clarify"] == 0 and r_typed["calls"]["generate"] == 1
    assert r_typed["slots"]["school"] == {"value": "IG2I", "source": "clarify", "turn": 1}
    assert svc.checkpoint_stats() == {"threads": 0, "checkpoints": 0, "writes": 0, "blobs": 0}

    # C. mt-13 等待追问时发含选项值的完整新问题 → 必须取消旧追问，回答新问题
    r_p13 = client.post("/chat", json={"message": "交换生春季学期什么时候开学？", "as_of": "2026-12-11", "enable_clarify": True}).json()
    assert r_p13["status"] == "clarify"
    r_cancel = client.post(
        "/chat",
        json={"message": "IG2I 在 Lens 的地址是什么？", "session_id": r_p13["session_id"], "enable_clarify": True},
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
