"""校区与来源隔离。版面和数据库测试使用合成内容。"""
import csv
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.agent.ambiguity import evaluate_gate
from app.agent.chat import dict_to_hit, hit_to_dict
from app.agent.tools import ToolCtx, read_section, versions_for
from app.campuses import CAMPUS_LENS, CAMPUS_VILLENEUVE, question_campus
from app.ingest.chunker import chunk_section
from app.ingest.models import Line, Section
from app.ingest.pdf_parser import build_sections
from app.ingest.scope import section_campus_scopes
from app.ingest.store import write_document
from app.retrieval.hits import fetch_hits
from app.retrieval.pipeline import retrieve_more
from app.retrieval.rewrite import Rewrite
from app.retrieval.versioning import apply_versions
from evals import check_multiturn as cm, run_multiturn as rm
from tests.test_versioning import TODAY, _hit, fam_db  # noqa: F401
from tests.test_versions import _doc, test_db  # noqa: F401


def block(key, heading, text="", start=1, end=1, layout=True):
    return Section(key, "demo", None, 2, "heading", heading, [heading],
                   page_start=start, page_end=end, text=[text], layout_block=layout)


def test_page_inheritance_excludes_mixed_pages_spanning_sections_and_plain_text():
    first = block("a", "Site de Lens")
    mixed = block("b", "Information pour Lens et Villeneuve d’Ascq")
    plain = block("c", "General procedures")
    span = block("d", "Other procedures", end=2)
    another = block("e", "Resources", start=2, end=2)
    general = block("f", "Handbook", "Address of one office in Lens", layout=False)
    assert section_campus_scopes([first, mixed, plain, span, another, general]) == {
        "a": CAMPUS_LENS, "b": None, "c": None, "d": None, "e": None, "f": None}
    assert section_campus_scopes([first, plain, span, another]) == {
        "a": CAMPUS_LENS, "c": CAMPUS_LENS, "d": None, "e": None}
    assert section_campus_scopes([general, replace(plain, layout_block=False)]) == {"c": None, "f": None}
    assert question_campus("Lens et Villeneuve") is None


def test_layout_groups_respect_column_and_page_boundaries():
    lines = [
        Line(page, title, 14, True, column=col, top=0, bottom=15)
        for page, col, title in [(1, "L", "First"), (1, "R", "Second"), (2, "R", "Third")]
    ]
    groups = [s for s in build_sections("other", "Document", lines) if s.layout_block]
    assert [(s.page_start, s.heading) for s in groups] == [(1, "First"), (1, "Second"), (2, "Third")]


def test_scoped_retrieval_renumbering_shared_and_private(test_db):
    ranked = []
    for key, title, access in [
        ("alpha", "Lens", "public"), ("renamed", "Lens", "public"),
        ("beta", "Villeneuve", "public"), ("both", "Lens et Villeneuve", "public"),
        ("private", "Lens", "private"),
    ]:
        rec = replace(_doc(key, "fr", "x")[0], access=access)
        s = replace(block(key + "#root", title, "assistance procédure contact"), doc_id=key, level=0, kind="root")
        chunks = chunk_section(s, "fr")
        if key == "beta":
            chunks.append(replace(chunks[0], chunk_id=s.section_id + ":1", seq=1, text="suite", char_count=5))
        write_document(test_db, rec, [s], chunks)
        ranked.append((chunks[0].chunk_id, 1.0))

    lens = fetch_hits(test_db, ranked, False, campus=CAMPUS_LENS)
    assert [h.doc_id for h in lens] == ["alpha", "renamed", "both"]
    assert dict_to_hit(hit_to_dict(lens[0])).scope == {"campus": [CAMPUS_LENS]}
    assert [h.doc_id for h in fetch_hits(test_db, ranked, False, campus=CAMPUS_VILLENEUVE)] == ["beta", "both"]
    hits = fetch_hits(test_db, ranked, False)
    gate = evaluate_gate(None, hits, standalone="Where can I get help?", lang="en",
                         slots_used={}, as_of=TODAY, include_private=False)
    assert gate.triggered_rule == "C"
    # 故意让两次检索都返回跨校区和非公开候选，避免空结果掩盖过滤失效。
    index = SimpleNamespace(search=lambda query, limit: ranked)
    q = "Lens"
    extra = retrieve_more(test_db, index, lambda: None, "mock", q, Rewrite(q), ["Villeneuve"],
                          False, False, [], 6)
    assert {h.doc_id for h in extra} == {"alpha", "renamed", "both"}
    ctx = ToolCtx(test_db, index, lambda: None, "mock", q, Rewrite(q), hits)
    beta = next(h for h in hits if h.doc_id == "beta")
    assert read_section(ctx, beta).status == "no_new"
    assert read_section(replace(ctx, question="Villeneuve"), beta).info["added_chunks"] == 1


def test_version_expansion_keeps_original_campus(fam_db):
    fam_db.execute("UPDATE chunk SET scope = %s::jsonb WHERE chunk_id = 'new#root:0'",
                   (json.dumps({"campus": [CAMPUS_VILLENEUVE]}),))
    old = _hit(fam_db, "old")
    hits = apply_versions(fam_db, [old], "Lens", TODAY, "m", False, campus=CAMPUS_LENS)
    assert [h.doc_id for h in hits] == ["old"]
    ctx = ToolCtx(fam_db, None, lambda: None, "m", "Lens", Rewrite("Lens"), [old],
                  versions=True, as_of=TODAY)
    result = versions_for(ctx, old)
    assert result.status == "ok" and not result.hits
    assert [h.doc_id for h in versions_for(replace(ctx, question="Villeneuve"), old).hits] == ["new"]


def test_safety_dataset_public_only_and_snapshot_consistent(tmp_path, monkeypatch):
    revised = cm.load_dialogues(False, "revised")
    current = cm.load_dialogues(False, "safety")
    assert cm.check_structure(current) == []
    manifest = Path(__file__).resolve().parents[1] / "metadata" / "public-manifest.csv"
    with manifest.open(encoding="utf-8-sig") as stream:
        public = {row["doc_id"] for row in csv.DictReader(stream) if row["status"] == "done"}
    changes = json.loads(cm.SAFETY_PUBLIC_FILE.with_name("multiturn-dev-safety-changes.json").read_text())["affected_turns"]
    changed = {}
    for old, new in zip(revised, current, strict=True):
        assert old["id"] == new["id"]
        for a, b in zip(old["turns"], new["turns"], strict=True):
            assert a["user"] == b["user"] and a["t"] == b["t"]
            assert all(e["doc_id"] in public for g in b["evidence"] for e in g)
            if a != b:
                changed[f"{old['id']}#{a['t']}"] = {f: {"old": a[f], "new": b[f]}
                    for f in ("points", "evidence", "must_not_say") if a[f] != b[f]}
    assert changed == changes and len(changed) == 8
    args = SimpleNamespace(mode="replay", phase="rewrite", tag="probe", private=False, dataset="safety")
    path = rm.result_path(args)
    args.dataset = "revised"
    assert path != rm.result_path(args)
    monkeypatch.setattr(cm, "SAFETY_PRIVATE_FILE", tmp_path / "absent")
    with pytest.raises(FileNotFoundError, match="safety"):
        cm.load_dialogues(True, "safety")
