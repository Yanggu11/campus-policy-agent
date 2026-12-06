from pathlib import Path

from app.ingest.manifest import DocRecord
from app.ingest.store import _date, doc_kind


def rec(title: str, type_: str = "pdf") -> DocRecord:
    return DocRecord("cl-1", title, type_, "fr", "public", Path("x"), "", "", "")


def test_doc_kind():
    assert doc_kind(rec("Règlement des études")) == "regulation"
    assert doc_kind(rec("Calendrier général")) == "calendar"
    assert doc_kind(rec("Welcome guide")) == "guide"
    assert doc_kind(rec("Scolarité", "html")) == "webpage"


def test_incomplete_dates_become_null():
    assert str(_date("2026-07-03")) == "2026-07-03"
    assert _date("2026-07") is None and _date("") is None
