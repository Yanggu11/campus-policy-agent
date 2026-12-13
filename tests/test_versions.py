"""版本元数据：校验规则（单元测试）和"重新入库后版本关系不丢"（集成测试，用临时数据库）。"""
import uuid
from pathlib import Path

import psycopg
import pytest

from app.config import settings
from app.ingest.manifest import DocRecord
from app.ingest.models import Chunk, Section
from app.ingest.store import write_document
from app.versions import (State, VersionRow, _before, _cycle, _statements, current_state, desired_state, diff,
                          load_versions, report, rows_from_manifest, save_versions, validate, write)

DOCS = {"a": {"lang": "fr"}, "b": {"lang": "en"}, "c": {"lang": "fr"}, "d": {"lang": "fr"}}


def good_rows() -> list[VersionRow]:
    return [
        VersionRow("a", "fam", "Consignes", translation_of="b", academic_year="2026-27", validity="active"),
        VersionRow("b", "fam", "Consignes", translation_of="a", academic_year="2026-27", validity="active"),
        VersionRow("c", "fam", "Consignes", supersedes=["a"], academic_year="2027-28", validity="active"),
        VersionRow("d", "d", "Autre"),
    ]


def errs(rows, docs=DOCS):
    return validate(rows, docs)[0]


def test_good_rows_pass():
    assert errs(good_rows()) == []


def test_partial_dates_compare_on_common_prefix():
    assert _before("2021-02", "2021-09-16") is True
    assert _before("2021", "2021-09-16") is None          # 只知道年份，判断不了
    assert _before("2027-28", "2026-27") is False
    assert _before("", "2026") is None


def test_missing_and_duplicate_rows():
    rows = good_rows()[:3]
    assert any("没有这一行" in e for e in errs(rows))
    assert any("重复" in e for e in errs(good_rows() + [VersionRow("d", "d", "Autre")]))


def test_translation_must_be_symmetric_same_family_other_language():
    rows = good_rows()
    rows[1].translation_of = ""
    assert any("不对称" in e for e in errs(rows))
    rows = good_rows()
    rows[1].family_id = "x"
    assert any("不在同一族" in e for e in errs(rows))
    docs = {**DOCS, "b": {"lang": "fr"}}
    assert any("语言相同" in e for e in errs(good_rows(), docs))
    rows = good_rows()
    rows[1].validity = "archived"
    assert any("一个 active、一个 archived" in e for e in errs(rows))


def test_supersedes_checks():
    rows = good_rows()
    rows[2].supersedes = ["c"]
    assert any("不能取代自己" in e for e in errs(rows))
    rows = good_rows()
    rows[2].supersedes = ["d"]
    assert any("不在同一族" in e for e in errs(rows))
    rows = good_rows()
    rows[2].academic_year = "2025-26"                     # 新版的学年比旧版还早：多半写反了
    assert any("写反" in e for e in errs(rows))
    rows = good_rows()
    rows[2].supersedes = ["zz"]
    assert any("不在入库文档里" in e for e in errs(rows))


def test_cycle_detected():
    assert _cycle({"a": ["b"], "b": ["c"], "c": ["a"]}) is not None
    assert _cycle({"a": ["b"], "b": ["c"]}) is None
    rows = good_rows()
    rows[0].supersedes = ["c"]
    assert any("有环" in e for e in errs(rows))


def test_superseded_but_active_same_year_warns():
    rows = good_rows()
    rows[2].academic_year = "2026-27"
    _, warns = validate(rows, DOCS)
    assert any("仍标 active" in w for w in warns)


def test_field_formats():
    rows = good_rows()
    rows[3].academic_year = "2026-28"
    rows[3].issued_on = "2026/05"
    rows[3].effective_from = "2026-09"
    e = errs(rows)
    assert any("academic_year" in x for x in e) and any("issued_on" in x for x in e) and any("effective_from" in x for x in e)
    rows = good_rows()
    rows[3].effective_from, rows[3].effective_to = "2027-01-01", "2026-01-01"
    assert any("晚于" in x for x in errs(rows))


def test_overlapping_active_windows_in_same_family():
    rows = good_rows()
    rows[2].academic_year = rows[0].academic_year = "2026-27"
    rows[1].academic_year = "2026-27"
    rows[0].effective_from, rows[2].effective_from = "2026-09-01", "2026-10-01"
    assert any("重叠" in e for e in errs(rows))


def test_family_title_must_match():
    rows = good_rows()
    rows[2].family_title = "Autre titre"
    assert any("family_title 不一致" in e for e in errs(rows))


def test_manifest_disagreement_is_only_a_warning():
    m = {"a": DocRecord("a", "t", "pdf", "fr", "public", Path("x"), "", "", "archived", pair_id="b")}
    e, w = validate(good_rows(), DOCS, m)
    assert e == [] and any("validity 和 manifest 不一致" in x for x in w)


def test_init_from_manifest_merges_translation_pairs(tmp_path):
    recs = [DocRecord("cl-2", "Scolarité", "html", "fr", "public", Path("x"), "", "", "", pair_id="cl-3"),
            DocRecord("cl-3", "Academic affairs", "html", "en", "public", Path("x"), "", "", "", pair_id="cl-2",
                      effective_date="2026-07")]
    rows = rows_from_manifest(recs)
    assert [r.family_id for r in rows] == ["cl-2", "cl-2"]
    assert rows[1].issued_on == "2026-07" and rows[1].family_title == "Scolarité"
    path = tmp_path / "versions.csv"
    rows[1].supersedes = ["x", "y"]
    save_versions(path, rows)
    assert load_versions(path)[1].supersedes == ["x", "y"]


def test_desired_state_skips_links_to_missing_docs():
    want, warns = desired_state(good_rows(), {"a", "c", "d"}, {})
    assert want.versions["a"]["translation_of"] is None
    assert ("c", "a", "manifest") in want.supersedes and len(warns) == 1


def test_diff_keeps_unmanaged_families_and_reports():
    cur = State({"a": {"title": "x", "publisher": None, "doc_kind": "other"},
                 "z": {"title": "z", "publisher": None, "doc_kind": "other"}},
                {"a": {"family_id": "a", "translation_of": None, "academic_year": None, "issued_on": None,
                       "effective_from": None, "effective_to": None, "validity": "unknown"},
                 "z": {"family_id": "z", "translation_of": None, "academic_year": None, "issued_on": None,
                       "effective_from": None, "effective_to": None, "validity": "unknown"}}, set())
    want, _ = desired_state(good_rows()[:1], {"a"}, {})
    ch = diff(cur, want)
    assert ch.family_drop == ["a"] and "fam" in ch.family_add     # z 不归 versions.csv 管（例如没加载非公开文档），保留
    assert "a" in ch.version_update and "族 fam" in report(ch)


def test_migration_split_ignores_comments():
    sql = "-- 注释；里面有分号\nALTER TABLE t ADD COLUMN x TEXT CHECK (x ~ '^\\d{4}-\\d{2}$');\nCREATE TABLE y (a int);"
    assert len(_statements(sql)) == 2


# ---------- 集成测试：临时数据库 ----------

INIT_SQL = Path(__file__).resolve().parent.parent / "db" / "init.sql"


@pytest.fixture
def test_db():
    name = f"campus_test_{uuid.uuid4().hex[:8]}"
    try:
        admin = psycopg.connect(settings.database_url, autocommit=True, connect_timeout=3)
    except psycopg.OperationalError:
        pytest.skip("数据库没启动")
    admin.execute(f"CREATE DATABASE {name}")
    url = settings.database_url.rsplit("/", 1)[0] + "/" + name
    conn = psycopg.connect(url)
    try:
        for stmt in _statements(INIT_SQL.read_text(encoding="utf-8")):
            conn.execute(stmt)
        conn.commit()
        yield conn
    finally:
        conn.close()
        admin.execute(f"DROP DATABASE {name}")
        admin.close()


def _doc(doc_id: str, lang: str, text: str):
    rec = DocRecord(doc_id, f"Doc {doc_id}", "pdf", lang, "private", Path("x"), "ENT", "", "",
                    local_path=f"raw/{doc_id}.pdf", sha256="0" * 64)
    root = Section(f"{doc_id}#root", doc_id, None, 0, "root", rec.title, [rec.title])
    chunk = Chunk(f"{doc_id}#root:0", root.section_id, 0, text, lang if lang != "fr+en" else "fr", len(text))
    return rec, [root], [chunk]


def _sync(conn, rows, docs):
    want, _ = desired_state(rows, {d for (d,) in conn.execute("SELECT doc_id FROM document_version")},
                            {d: {"publisher": None, "doc_kind": "regulation"} for d in docs})
    ch = diff(current_state(conn), want)
    write(conn, ch, want)
    return ch


def test_reingest_keeps_version_links(test_db):
    conn = test_db
    for d, lang in [("a", "fr"), ("b", "en"), ("c", "fr"), ("d", "fr")]:
        write_document(conn, *_doc(d, lang, f"texte {d}"))
    rows = good_rows()
    assert _sync(conn, rows, DOCS).count() > 0
    before = current_state(conn)
    assert ("c", "a", "manifest") in before.supersedes and before.versions["a"]["family_id"] == "fam"

    # 重新入库 a 和 c（内容变了）：版本字段、取代关系、翻译关系都不能丢
    write_document(conn, *_doc("a", "fr", "texte a v2"))
    write_document(conn, *_doc("c", "fr", "texte c v2"))
    after = current_state(conn)
    assert after.versions == before.versions and after.supersedes == before.supersedes
    assert after.families == before.families
    assert conn.execute("SELECT text FROM chunk WHERE chunk_id = 'a#root:0'").fetchone()[0] == "texte a v2"
    # 再按 versions.csv 同步一次：没有变更（幂等）
    assert _sync(conn, rows, DOCS).count() == 0


def test_new_doc_gets_placeholder_family_then_joins(test_db):
    conn = test_db
    write_document(conn, *_doc("a", "fr", "x"))
    write_document(conn, *_doc("b", "en", "y"))
    assert {f for (f,) in conn.execute("SELECT family_id FROM document_family")} == {"a", "b"}
    rows = [VersionRow("a", "fam", "T", translation_of="b"), VersionRow("b", "fam", "T", translation_of="a")]
    _sync(conn, rows, {"a": {"lang": "fr"}, "b": {"lang": "en"}})
    assert {f for (f,) in conn.execute("SELECT family_id FROM document_family")} == {"fam"}   # 占位族删掉
    assert conn.execute("SELECT translation_of FROM document_version WHERE doc_id='a'").fetchone()[0] == "b"


def test_sync_leaves_no_open_transaction(test_db, tmp_path, capsys):
    """sync 之后调用方还要用同一个连接（例如生成向量）：不能留着隐式事务，否则后面的写入在关连接时被回滚。"""
    from app.versions import sync
    conn = test_db
    (tmp_path / "manifest.csv").write_text(
        "doc_id,title,url,type,lang,pair_id,publisher,effective_date,version,status,local_path,sha256,downloaded_at,validity\n"
        "a,Doc a,ENT,pdf,fr,b,,,,private_local,raw/a.pdf,,,\n"
        "b,Doc b,ENT,pdf,en,a,,,,private_local,raw/b.pdf,,,\n", encoding="utf-8")
    save_versions(tmp_path / "versions.csv",
                  [VersionRow("a", "fam", "T", translation_of="b"), VersionRow("b", "fam", "T", translation_of="a")])
    write_document(conn, *_doc("a", "fr", "x"))
    write_document(conn, *_doc("b", "en", "y"))
    ch = sync(conn, tmp_path, include_private=True, write_db=False)      # dry-run：只查询
    assert ch.count() > 0 and "dry-run" in capsys.readouterr().out
    assert conn.info.transaction_status == psycopg.pq.TransactionStatus.IDLE


def test_report_flags_lost_translation():
    cur, _ = desired_state(good_rows(), {"a", "b", "c", "d"}, {})
    rows = good_rows()
    rows[0].translation_of = rows[1].translation_of = ""
    want, _ = desired_state(rows, {"a", "b", "c", "d"}, {})
    assert "翻译关系会被删掉" in report(diff(cur, want))


def test_backup_then_restore(test_db, tmp_path):
    from app.versions import backup, restore
    conn = test_db
    for d, lang in [("a", "fr"), ("b", "en"), ("c", "fr"), ("d", "fr")]:
        write_document(conn, *_doc(d, lang, d))
    _sync(conn, good_rows(), DOCS)
    before = current_state(conn)
    path = backup(conn, tmp_path)
    rows = good_rows()
    rows[2].supersedes, rows[2].validity = [], "archived"
    _sync(conn, rows, DOCS)
    assert current_state(conn).supersedes == set()
    restore(conn, path)
    after = current_state(conn)
    assert after.versions == before.versions and after.supersedes == before.supersedes


def test_export_public_drops_private_links_and_ids(tmp_path):
    """公开元数据导出：只有公开文档；指向非公开文档的关系去掉，依据里的非公开编号换掉，备注不导出。"""
    import csv
    from app.versions import export_public, save_versions
    with (tmp_path / "manifest.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["doc_id", "title", "url", "status", "pair_id", "notes"])
        w.writeheader()
        w.writerow({"doc_id": "cl-001", "title": "A", "url": "u", "status": "done", "pair_id": "cl-900",
                    "notes": "内部备注"})
        w.writerow({"doc_id": "cl-900", "title": "S", "url": "", "status": "private", "pair_id": "cl-001"})
    save_versions(tmp_path / "versions.csv", [
        VersionRow("cl-001", "f", "F", translation_of="cl-900", supersedes=["cl-900"], validity="active",
                   basis="和 cl-900 对照，cl-001 是现行"),
        VersionRow("cl-900", "f", "F", translation_of="cl-001", validity="active")])
    m, v = export_public(tmp_path, tmp_path / "out")
    text = m.read_text(encoding="utf-8") + v.read_text(encoding="utf-8")
    assert "cl-900" not in text and "内部备注" not in text and "非公开文件" not in text   # 提到非公开文件的依据整段不导出
    rows = load_versions(v)
    assert [r.doc_id for r in rows] == ["cl-001"] and rows[0].translation_of == "" and rows[0].supersedes == []


def test_migrate_runs_only_pending_scripts(test_db, tmp_path, monkeypatch, capsys):
    """数据库停在 001（没有记录表、没有 002 的列）：migrate 补记 001，只执行 002；再跑一次什么都不做。"""
    import app.versions as v
    conn = test_db
    for stmt in ["DROP TABLE schema_migration", "ALTER TABLE document_version DROP COLUMN version_status",
                 "ALTER TABLE document_version DROP COLUMN confidence", "ALTER TABLE document_version DROP COLUMN checked_at",
                 "ALTER TABLE document_version DROP COLUMN basis", "ALTER TABLE version_supersedes DROP COLUMN status"]:
        conn.execute(stmt)
    conn.commit()
    monkeypatch.setattr(v, "BACKUP_DIR", tmp_path)
    v.migrate(conn, write_db=True)
    out = capsys.readouterr().out
    assert "已执行 002_version_status.sql" in out and "001_version_chain" not in out.split("已备份")[1]
    names = [n for (n,) in conn.execute("SELECT name FROM schema_migration ORDER BY name")]
    assert names == ["001_version_chain.sql", "002_version_status.sql"]
    assert conn.execute("SELECT version_status FROM document_version LIMIT 1").fetchall() == []
    v.migrate(conn, write_db=True)
    assert "没有要执行的迁移" in capsys.readouterr().out
    assert conn.info.transaction_status.name == "IDLE"
