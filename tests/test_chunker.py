from app.ingest.chunker import HI, LO, chunk_section, detect_lang, pack, split_sentences
from app.ingest.models import Section


def sec(text: list[str], kind: str = "heading") -> Section:
    return Section("cl-x#t3/r", "cl-x", "cl-x#t3", 2, kind, "Rattrapages", ["Doc", "Titre 3", "Rattrapages"], text=text)


def test_chunk_starts_with_section_path():
    c = chunk_section(sec(["Une phrase courte."]), "fr")[0]
    assert c.text.startswith("[Titre 3 › Rattrapages] ")      # 根标题（文档名）不重复写
    assert c.chunk_id == "cl-x#t3/r:0"


def test_long_section_split_within_bounds_with_overlap():
    sentences = [f"Phrase numéro {i} qui décrit une règle du règlement des études." for i in range(40)]
    blocks = pack(sentences)
    assert len(blocks) > 1
    assert all(len(b) <= HI for b in blocks)
    assert all(len(b) >= LO for b in blocks[:-1])               # 只有最后一块可以偏短
    last_of_first = blocks[0].split(". ")[-1]
    assert blocks[1].startswith(last_of_first.rstrip("."))      # 相邻块重叠一句


def test_very_long_sentence_is_hard_split():
    assert all(len(b) <= HI for b in pack(["mot " * 600]))


def test_bullets_become_separate_sentences():
    assert split_sentences("Objectifs : • Comprendre • Agir") == ["Objectifs :", "• Comprendre", "• Agir"]


def test_table_section_one_chunk_per_row():
    chunks = chunk_section(sec(["Grade: A | Score: 4", "Grade: B | Score: 3.5"], kind="table"), "fr")
    assert [c.text.split("] ")[1] for c in chunks] == ["Grade: A | Score: 4", "Grade: B | Score: 3.5"]


def test_empty_section_has_no_chunk():
    assert chunk_section(sec([]), "fr") == []


def test_lang_detection_only_for_bilingual_docs():
    assert detect_lang("The student must validate the visa", "fr+en") == "en"
    assert detect_lang("L'étudiant doit valider le visa pour la durée des études", "fr+en") == "fr"
    assert detect_lang("anything", "en") == "en"
