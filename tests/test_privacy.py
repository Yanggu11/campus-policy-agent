from app.ingest.chunker import chunk_section
from app.ingest.models import Section
from app.ingest.privacy import scrub


def test_personal_email_masked_institutional_kept():
    out = scrub("Contact : jean.dupont@gmail.com ou scolarite.ecole@centralelille.fr")
    assert "gmail" not in out
    assert "scolarite.ecole@centralelille.fr" in out


def test_phone_numbers_not_touched():
    # 校园紧急电话必须保留：电话号码不做自动屏蔽
    assert scrub("En cas d'urgence : 06 08 00 00 00") == "En cas d'urgence : 06 08 00 00 00"


def test_chunks_are_scrubbed():
    sec = Section("cl-x#a", "cl-x", None, 1, "heading", "Contacts", ["Doc", "Contacts"],
                  text=["Écrire à prof.perso@hotmail.fr pour les questions."])
    assert "hotmail" not in chunk_section(sec, "fr")[0].text
