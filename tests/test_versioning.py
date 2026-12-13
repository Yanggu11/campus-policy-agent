"""版本感知检索（app/retrieval/versioning.py）：状态判断、学年解析、同族补版本、公开 / 非公开隔离、lookup_versions。"""
from dataclasses import replace
from datetime import date

import pytest

from app.retrieval.hits import Hit
from app.retrieval.versioning import (VMeta, academic_year_of, apply_versions, load_meta, lookup_versions,
                                      status_of, target_year)
from tests.test_versions import _doc, test_db  # noqa: F401  （test_db 是夹具）

TODAY = date(2026, 12, 11)


def meta(doc_id, family="f", lang="en", year=None, issued=None, validity="unknown", checked=TODAY,
         access="public", eff_from=None, eff_to=None, tr=None, status="confirmed") -> VMeta:
    return VMeta(doc_id, family, "F", lang, access, year, issued, eff_from, eff_to, validity, status, "high",
                 checked, "", tr)


def link(m: dict, new: str, old: str, status: str):
    m[new].supersedes.append((old, status))
    m[old].superseded_by.append((new, status))


def st(m, d, as_of=TODAY, q=""):
    return status_of(m[d], m, as_of, target_year(q))


# ---------- 学年 ----------

@pytest.mark.parametrize("q,want", [
    ("2026-27 学年交换生要修多少学分？", "2026-27"),
    ("academic year 2025/2026 courses", "2025-26"),
    ("2027 年秋季入学的双学位", "2027-28"),
    ("rentrée 2027", "2027-28"),
    ("Fall 2026 deadline", "2026-27"),
    ("2027 年有什么变化", None),                  # 只有一个年份：不猜
    ("电话 2026-2030 号段", None),                # 不是相邻两年
])
def test_target_year(q, want):
    assert target_year(q) == want


def test_academic_year_starts_in_september():
    assert academic_year_of(date(2026, 12, 12)) == "2026-27"
    assert academic_year_of(date(2027, 8, 31)) == "2026-27"
    assert academic_year_of(date(2027, 9, 1)) == "2027-28"


# ---------- 状态 ----------

def fact_sheets():
    m = {d: meta(d, year=y, issued=i, validity=v) for d, y, i, v in [
        ("fs1", "2025-26", "2025-02", "archived"), ("fs2", "2025-26", "2025-09", "archived"),
        ("fs3", "2026-27", "2026-02", "archived"), ("fs4", "2026-27", "2026-09", "active")]}
    link(m, "fs2", "fs1", "proposed")
    link(m, "fs4", "fs3", "proposed")
    return m


def test_current_version_has_plain_label():
    s = st(fact_sheets(), "fs4")
    assert s.code == "current" and not s.outdated


def test_proposed_supersedes_is_soft():
    s = st(fact_sheets(), "fs3")
    assert s.code == "superseded" and s.prefer == ["fs4"] and not s.hard
    assert "未经确认" in s.note


def test_confirmed_supersedes_is_hard():
    m = fact_sheets()
    m["fs4"].supersedes = [("fs3", "confirmed")]
    m["fs3"].superseded_by = [("fs4", "confirmed")]
    assert st(m, "fs3").hard


def test_old_year_points_to_newest_available_year():
    s = st(fact_sheets(), "fs2")
    assert s.code == "other_year" and s.prefer == ["fs4"]


def test_question_year_picks_that_year():
    m = fact_sheets()
    assert st(m, "fs2", q="2025-26 学年的学费").code == "current"
    s = st(m, "fs4", q="2025-26 学年的学费")
    assert s.code == "other_year" and "fs2" in s.prefer


def test_historical_as_of():
    """as_of 在 2025-10：2025-09 版是当时的版本，2026 年发布的还不存在。"""
    m = fact_sheets()
    past = date(2025, 10, 1)
    assert st(m, "fs2", past).code not in ("other_year", "superseded", "expired")
    assert st(m, "fs4", past).code == "unpublished"
    assert st(m, "fs1", past).code == "superseded"


def test_parallel_cohorts_ask_for_clarification():
    """两个批次同时有效（双学位 2026-27 / 2027-28）：问题没写学年时两版都给、请用户确认。"""
    m = {"a": meta("a", year="2026-27", validity="active"), "b": meta("b", year="2027-28", validity="active")}
    s = st(m, "a")
    assert s.code == "parallel" and s.prefer == ["b"] and "确认" in s.note
    assert st(m, "b").code == "parallel"
    assert st(m, "b", q="2027-28 入学的批次").code == "current"


def test_unknown_gets_no_note():
    m = {"x": meta("x")}
    s = st(m, "x")
    assert s.code == "unknown" and s.note == ""


def test_validity_only_holds_from_checked_at():
    """validity=active 只代表核对那天：as_of 早于核对日时不算"现行"。"""
    m = {"x": meta("x", validity="active", checked=date(2026, 12, 1))}
    assert st(m, "x").code == "current"
    assert st(m, "x", date(2024, 1, 1)).code == "unknown"
    assert st(m, "x", date(2026, 11, 1)).code == "current"       # 同一学年里、核对日之前：仍算


def test_cohort_checked_after_as_of_is_still_parallel():
    m = {"a": meta("a", year="2026-27", validity="active", checked=date(2026, 12, 12)),
         "b": meta("b", year="2027-28", validity="active", checked=date(2026, 12, 12))}
    assert st(m, "a", date(2026, 12, 11)).code == "parallel"


def test_archived_without_newer_sibling():
    m = {"x": meta("x", year="2020-21", validity="archived")}
    s = st(m, "x")
    assert s.code == "expired" and "archived" in s.note


def test_explicit_dates():
    m = {"x": meta("x", eff_from=date(2027, 1, 1)), "y": meta("y", family="g", eff_to=date(2026, 6, 30))}
    assert st(m, "x").code == "not_effective"
    assert st(m, "y").code == "expired"


def test_older_edition_by_issue_date():
    m = {"old": meta("old", issued="2024-07", validity="archived"), "new": meta("new", issued="2025-04")}
    s = st(m, "old")
    assert s.code == "older_edition" and s.prefer == ["new"]


def test_translation_is_not_a_sibling_edition():
    m = {"fr": meta("fr", lang="fr", year="2026-27", validity="active"),
         "en": meta("en", lang="en", year="2026-27", validity="active", tr="fr")}
    m["fr"].translation_of = "en"
    assert st(m, "fr").code == "current"


def test_prefer_picks_same_language():
    m = {"old": meta("old", lang="fr", year="2025-26", validity="archived"),
         "nfr": meta("nfr", lang="fr", year="2026-27", validity="active", tr="nen"),
         "nen": meta("nen", lang="en", year="2026-27", validity="active", tr="nfr")}
    assert st(m, "old").prefer == ["nfr"]


# ---------- 数据库：补同族版本、隔离 ----------

def _put(conn, doc_id, access, vec, lang="en", text=None):
    from app.ingest.store import write_document
    rec, secs, chunks = _doc(doc_id, lang, text or f"text of {doc_id}")
    rec = replace(rec, access=access)
    write_document(conn, rec, secs, chunks)
    conn.execute("INSERT INTO embedding VALUES (%s, 'm', %s)", (chunks[0].chunk_id, str(vec)))


def _family(conn, fam, docs, **fields):
    conn.execute("""INSERT INTO document_family (family_id, title, doc_kind) VALUES (%s, %s, 'regulation')
                    ON CONFLICT DO NOTHING""", (fam, fam))
    for d, kv in docs.items():
        sets = ", ".join(f"{k} = %s" for k in kv)
        conn.execute(f"UPDATE document_version SET family_id = %s, {sets} WHERE doc_id = %s", (fam, *kv.values(), d))
    conn.commit()


def _hit(conn, doc_id):
    from app.retrieval.hits import fetch_hits
    return fetch_hits(conn, [(f"{doc_id}#root:0", 1.0)], True)[0]


def vec(i):
    v = [0.0] * 1024
    v[i] = 1.0
    return v


@pytest.fixture
def fam_db(test_db):
    conn = test_db
    _put(conn, "old", "public", vec(1))          # 各版本内容不同（向量不同），否则会被当成相同内容并掉
    _put(conn, "new", "public", vec(0))
    _put(conn, "secret", "private", vec(2))
    _family(conn, "fam", {"old": {"academic_year": "2025-26", "validity": "archived"},
                          "new": {"academic_year": "2026-27", "validity": "active"},
                          "secret": {"academic_year": "2027-28", "validity": "active"}})
    conn.execute("INSERT INTO version_supersedes (doc_id, supersedes, status) VALUES ('secret', 'new', 'proposed')")
    conn.commit()
    return conn


def test_apply_adds_newer_version_before_old(fam_db):
    out = apply_versions(fam_db, [_hit(fam_db, "old")], "q", TODAY, "m", include_private=False)
    assert [h.doc_id for h in out] == ["new", "old"]
    assert out[0].added_by_version and out[1].version_code == "other_year"


def test_public_instance_never_sees_private_relations(fam_db):
    """公开实例：非公开的新版和它的取代关系当作不存在，new 仍是现行版本。"""
    m = load_meta(fam_db, include_private=False)
    assert "secret" not in m and m["new"].superseded_by == []
    out = apply_versions(fam_db, [_hit(fam_db, "new")], "q", TODAY, "m", include_private=False)
    assert [h.doc_id for h in out] == ["new"] and out[0].version_code == "current"
    assert lookup_versions(fam_db, "secret", include_private=False) == {"found": False}
    assert {v["doc_id"] for v in lookup_versions(fam_db, "old", as_of=TODAY)["versions"]} == {"old", "new"}


def test_private_instance_sees_proposed_supersedes_softly(fam_db):
    out = apply_versions(fam_db, [_hit(fam_db, "new")], "q", TODAY, "m", include_private=True)
    assert [h.doc_id for h in out] == ["secret", "new"]   # 未确认的取代：新版补进来排前面，旧版留着、加说明
    assert out[1].version_code == "superseded" and "未经确认" in out[1].version_note
    r = lookup_versions(fam_db, family_id="fam", as_of=TODAY, include_private=True)
    assert r["versions"][1]["superseded_by"] == [{"doc_id": "secret", "status": "proposed"}]


def test_lookup_with_academic_year(fam_db):
    r = lookup_versions(fam_db, "new", as_of=TODAY, academic_year="2025-26")
    assert r["applicable"] == ["old"] and not r["needs_clarification"]


def test_same_year_later_edition_wins():
    """同一学年两个版次（2025-06 和 2026-07）：旧版次指向新版次，不只是笼统地"过期"。"""
    m = {"old": meta("old", year="2025-26", issued="2025-06", validity="archived"),
         "new": meta("new", year="2025-26", issued="2026-07", validity="unknown")}
    s = st(m, "old")
    assert s.code == "older_edition" and s.prefer == ["new"]
    assert st(m, "new").code == "stale"               # 新版次本身也是上一学年的：提醒可能已经变化


def test_archived_today_is_unknown_in_the_past():
    """2026 年核对时已归档的检测说明，在 2021 年问时不能说"已过期"。"""
    m = {"x": meta("x", issued="2021-02-01", validity="archived", checked=date(2026, 12, 12))}
    assert st(m, "x").code == "expired"
    assert st(m, "x", date(2021, 10, 15)).code == "unknown"


def test_old_version_with_same_text_is_merged(fam_db):
    """旧版段落和新版段落正文逐字相同：并进新版那条，让出位置；只改了一个数字也留着。"""
    fam_db.execute("UPDATE chunk SET text = '[Old › A] Minor Course (2 ECTS)' WHERE chunk_id = 'old#root:0'")
    fam_db.execute("UPDATE chunk SET text = '[New › A] Minor  course (2 ECTS)' WHERE chunk_id = 'new#root:0'")
    fam_db.commit()
    out = apply_versions(fam_db, [_hit(fam_db, "new"), _hit(fam_db, "old")], "q", TODAY, "m", include_private=False)
    assert [h.doc_id for h in out] == ["new"] and out[0].also_in        # 正文相同：并掉
    fam_db.execute("UPDATE chunk SET text = '[New › A] Minor Course (1 ECTS)' WHERE chunk_id = 'new#root:0'")
    fam_db.commit()
    out = apply_versions(fam_db, [_hit(fam_db, "new"), _hit(fam_db, "old")], "q", TODAY, "m", include_private=False)
    assert [h.doc_id for h in out] == ["new", "old"]                     # 改了一个数字：留着


# ---------- 12-13 Codex 审查的回归 ----------

def test_published_next_year_version_is_upcoming_not_unpublished():
    """第 1 条：2026-02 发布的 2026-27 版（cl-153 的情形）在 2026-03-01 已经发布，只是管下一学年。"""
    m = fact_sheets()
    march = date(2026, 3, 1)
    s = st(m, "fs3", march)
    assert s.code == "upcoming" and "已发布" in s.note and s.prefer == ["fs2"]
    assert st(m, "fs4", march).code == "unpublished"           # 2026-09 才发布的：这才是没发布
    assert st(m, "fs2", march).code == "current"
    assert st(m, "fs3", march, q="2026-27 学年").code == "current"   # 问的就是下一学年：它就是适用版本


def test_future_year_without_issue_date_is_not_unpublished():
    m = {"a": meta("a", year="2025-26", validity="archived"), "b": meta("b", year="2026-27")}
    assert st(m, "b", date(2026, 3, 1)).code == "upcoming"


def test_prefer_never_points_to_unavailable_versions():
    """第 1 条：prefer 候选统一排除 as_of 时还没发布、还没生效的版本。"""
    m = {"old": meta("old", year="2025-26", validity="archived"),
         "pub": meta("pub", year="2026-27", issued="2026-11"),
         "eff": meta("eff", family="g", issued="2026-01", eff_from=date(2027, 1, 1)),
         "cur": meta("cur", family="g", issued="2025-01")}
    oct_ = date(2026, 10, 1)
    s = st(m, "old", oct_)
    assert "pub" not in s.prefer and s.code != "other_year"     # 2026-11 才发布：10 月时不能指向它
    assert st(m, "old", date(2026, 12, 1)).prefer == ["pub"]
    assert "eff" not in st(m, "cur").prefer                     # 写明 2027 年才生效：不能指向它
    assert st(m, "old", oct_, q="2026-27 学年").prefer == []    # 问的学年只有还没发布的版本


def test_unknown_status_does_not_fall_back_to_static_archived():
    """第 2 条：版本规则开着、检索层判 unknown（cl-108 在 2021-10-15）时，生成、Verifier、评判都不再按
    静态 archived 加过期提醒；规则关着时保留原行为。"""
    from app.verify import check
    from app.version_status import needs_notice, source_note
    assert source_note("archived", "", "unknown") == "" and not needs_notice("archived", "unknown")
    assert source_note("archived") .startswith("｜状态：archived") and needs_notice("archived")
    assert needs_notice("active", "other_year") and needs_notice("unknown", "upcoming")
    src = lambda v, code: [{"n": "1", "text": "Le port du masque est obligatoire.", "validity": v,
                            "citation": "[cl-108 · x]", "version": code}]
    kinds = lambda a, s: [i.kind for i in check(a, s)]
    assert kinds("必须戴口罩 [1]。", src("archived", "unknown")) == []
    assert kinds("必须戴口罩 [1]。", src("active", "other_year")) == ["archived_no_notice"]
    assert kinds("按上一学年的规定，必须戴口罩 [1]。", src("active", "other_year")) == []
    assert kinds("必须戴口罩 [1]。", src("archived", "")) == ["archived_no_notice"]


def test_merge_keeps_old_hit_whose_later_chunk_differs(fam_db):
    """第 3 条：同节合并的旧版结果第一块和新版相同、后面一块不同：整条留着。"""
    fam_db.execute("UPDATE chunk SET text = '[Old › A] Same intro' WHERE chunk_id = 'old#root:0'")
    fam_db.execute("UPDATE chunk SET text = '[New › A] Same intro' WHERE chunk_id = 'new#root:0'")
    fam_db.execute("""INSERT INTO chunk (chunk_id, section_id, seq, text, lang, char_count, content_hash)
                      SELECT 'old#root:1', section_id, 1, '[Old › A] Minor Course (2 ECTS)', lang, 30, 'h2'
                      FROM chunk WHERE chunk_id = 'old#root:0'""")
    fam_db.commit()
    old = _hit(fam_db, "old")
    old.chunk_ids = ["old#root:0", "old#root:1"]
    out = apply_versions(fam_db, [_hit(fam_db, "new"), old], "q", TODAY, "m", include_private=False)
    assert [h.doc_id for h in out] == ["new", "old"] and not out[0].also_in
    fam_db.execute("UPDATE chunk SET text = '[Old › A] Same intro' WHERE chunk_id = 'old#root:1'")
    fam_db.commit()
    old.chunk_ids = ["old#root:0", "old#root:1"]
    out = apply_versions(fam_db, [_hit(fam_db, "new"), old], "q", TODAY, "m", include_private=False)
    assert [h.doc_id for h in out] == ["new"]                   # 每一块都和新版相同：才并掉


def test_public_lookup_hides_basis_that_mentions_private_docs(fam_db):
    """第 4 条：依据里提到看不到的文档时，公开实例不给这段依据（cl-090 的依据提到非公开的 cl-060）。"""
    fam_db.execute("UPDATE document_version SET basis = '比 cl-999 晚一个版次' WHERE doc_id = 'new'")
    fam_db.execute("UPDATE document_version SET basis = '官网旧版' WHERE doc_id = 'old'")
    fam_db.commit()
    pub = {v["doc_id"]: v["basis"] for v in lookup_versions(fam_db, "new", as_of=TODAY)["versions"]}
    assert pub == {"old": "官网旧版", "new": None}
    priv = {v["doc_id"]: v["basis"] for v in lookup_versions(fam_db, "new", as_of=TODAY, include_private=True)["versions"]}
    assert priv["new"] == "比 cl-999 晚一个版次"


def test_explicit_year_beats_supersedes_from_another_year():
    """问 2025-26：2026-27 的二月版（被九月版取代）应指向 2025-26 版，而不是九月版（vd-03）。"""
    m = fact_sheets()
    s = st(m, "fs3", q="2025-26 学年")
    assert s.code == "other_year" and s.prefer == ["fs2"]
    assert st(m, "fs1", q="2025-26 学年").code == "superseded"      # 同一学年被更新的版次取代：仍按取代
