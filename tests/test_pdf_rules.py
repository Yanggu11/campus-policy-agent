"""PDF 规则的单元测试：用手造的 Line，不依赖任何真实文档（仓库里不放原始文件）。"""
from app.ingest.models import Line
from app.ingest.pdf_parser import build_sections, clean_table, heading_levels, repeated_keys, strip_headers


def pages_with_header(n: int) -> list[Line]:
    """每页：页眉 + 4 行正文 + 页码，接近真实排版。"""
    lines = []
    for p in range(1, n + 1):
        lines.append(Line(p, "École Test", 10))
        lines += [Line(p, f"Paragraphe {i} de la page {p}.", 10) for i in range(4)]
        lines.append(Line(p, f"{p}/{n}", 10))
    return lines


def test_header_and_page_number_removed():
    kept = [ln.text for ln in strip_headers(pages_with_header(4))]
    assert "École Test" not in kept
    assert not any(t.endswith("/4") for t in kept)   # '1/4'、'2/4' 换成 '#/#' 后算同一行
    assert "Paragraphe 2 de la page 1." in kept


def test_body_lines_differing_only_by_number_are_kept():
    # 页中间的"Paragraphe 2 de la page 1/2/3/4"换成 # 后完全相同，但不在页边，不能当页眉删掉
    kept = [ln.text for ln in strip_headers(pages_with_header(4))]
    assert sum(t.startswith("Paragraphe 2 de la page") for t in kept) == 4


def test_no_header_detection_on_short_docs():
    assert repeated_keys(pages_with_header(2)) == set()   # 少于 3 页不判断，避免误删


def test_heading_levels_from_bold_and_size():
    lines = [Line(1, "Titre 1 : A", 14, True), Line(1, "Rattrapages", 11, True),
             Line(1, "Texte normal " * 20, 11, False)]
    assert heading_levels(lines) == {14: 1, 11: 2}


def test_sections_follow_titre_and_unnumbered_headings():
    lines = [
        Line(1, "Titre 3 : Contrôle des connaissances", 14, True),
        Line(1, "Rattrapages", 11, True),
        Line(1, "En cas de non-validation, l'élève passe une épreuve de rattrapage.", 11),
        Line(2, "Titre 4 : Validation", 14, True),
    ] + [Line(2, "Texte courant de remplissage pour fixer la taille du corps.", 11)] * 5
    secs = build_sections("cl-x", "Doc", lines)
    ratt = next(s for s in secs if s.heading == "Rattrapages")
    assert ratt.kind == "heading" and ratt.level == 2
    assert ratt.path == ["Doc", "Titre 3 : Contrôle des connaissances", "Rattrapages"]
    assert "épreuve de rattrapage" in ratt.text[0]
    assert next(s for s in secs if s.number == "Titre 4").level == 1


def test_bold_sentence_ending_with_period_is_not_heading():
    lines = [Line(1, "Ceci est une phrase en gras.", 11, True)] + [Line(1, "corps " * 10, 11)] * 3
    secs = build_sections("cl-x", "Doc", lines)
    assert [s.kind for s in secs] == ["root"]


def test_cover_and_infographic_sizes_do_not_set_levels():
    lines = [Line(1, "International students", 30, True), Line(4, "2,200", 40, True),
             Line(5, "Preparing", 20, True), Line(9, "Settling in France", 20, True),
             Line(5, "Visa", 12, True)] + [Line(p, "corps " * 10, 10) for p in range(1, 10)]
    levels = heading_levels(lines)
    assert levels[20] == 1 and levels[12] == 2
    assert 40 not in levels                       # 纯数字不是标题
    assert 30 not in levels                       # 只出现在一页的最大字号（封面）被去掉


def test_heading_wrapped_on_two_lines_is_merged():
    lines = [Line(5, "Preparing", 20, True), Line(5, "your arrival", 20, True), Line(5, "Texte.", 10),
             Line(9, "Settling in France", 20, True)] + [Line(p, "corps " * 10, 10) for p in range(1, 10)]
    heads = [s.heading for s in build_sections("cl-x", "Doc", lines) if s.kind == "heading"]
    assert heads == ["Preparing your arrival", "Settling in France"]


def test_label_headings_ending_with_colon_not_merged():
    lines = [Line(4, "Licences et Masters", 11, True), Line(4, "L3 et M1 Mathématique :", 11, True),
             Line(4, "Texte.", 10), Line(6, "Autre titre", 11, True)] + [Line(p, "corps " * 10, 10) for p in range(1, 8)]
    heads = [s.heading for s in build_sections("cl-x", "Doc", lines) if s.kind == "heading"]
    assert heads[:2] == ["Licences et Masters", "L3 et M1 Mathématique :"]


def test_table_becomes_rows_with_header():
    rows = clean_table([["", "Grade", "", "Score"], ["A+", None, "", "4,05"], ["B", "", "", "3.5"]])
    assert rows == [["Grade", "Score"], ["A+", "4,05"], ["B", "3.5"]]
    lines = [Line(1, "Annexe 4 : tableau", 11, True), Line(1, "[table]", table=rows)] + [Line(1, "corps " * 10, 11)] * 3
    table = next(s for s in build_sections("cl-x", "Doc", lines) if s.kind == "table")
    assert table.text == ["Grade: A+ | Score: 4,05", "Grade: B | Score: 3.5"]


def test_short_fragment_annex_collapses_into_figure():
    frag = ["École", "Centrale", "Lille", "Stage", "S8"]
    lines = [Line(1, "Annexe 2 : schéma", 11, True)] + [Line(1, t, 11) for t in frag] + [Line(2, "corps " * 10, 11)] * 3
    annex = next(s for s in build_sections("cl-x", "Doc", lines) if s.number == "Annexe 2")
    assert annex.kind == "figure"


def _chars(text):
    return [{"text": ch, "upright": True} for ch in text]


def test_lacks_spaces_only_for_pages_without_space_chars():
    # 正常排版：空格约占字母的 20%，照旧用默认规则；整页几乎没有空格字符（cl-044 那种）才按字号比例判断
    from types import SimpleNamespace
    from app.ingest.pdf_parser import lacks_spaces
    normal = SimpleNamespace(chars=_chars("Discipline Electives give students a choice of courses " * 3))
    glued = SimpleNamespace(chars=_chars("DisciplineElectives(24ECTS)CommonCoreCourses(1ECTS)" * 3))
    short = SimpleNamespace(chars=_chars("GUIDE"))                  # 字太少不判断
    assert not lacks_spaces(normal) and lacks_spaces(glued) and not lacks_spaces(short)


def test_text_outside_page_is_dropped():
    # cl-050 第 30 页：被裁掉的地址坐标在页面左边界外（x0=-137），人看不到，不该抽进库
    from app.ingest.pdf_parser import on_page
    page = (0, 0, 595, 842)
    c = {"object_type": "char"}
    inside = {**c, "x0": 100, "x1": 120, "top": 50, "bottom": 60}
    left_of_page = {**c, "x0": -137, "x1": -100, "top": 176, "bottom": 186}
    below_page = {**c, "x0": 100, "x1": 120, "top": 900, "bottom": 910}
    on_edge = {**c, "x0": -2, "x1": 10, "top": 50, "bottom": 60}       # 中心在页内：保留
    assert on_page(inside, page) and on_page(on_edge, page)
    assert not on_page(left_of_page, page) and not on_page(below_page, page)
    assert on_page({"object_type": "line", "x0": -50, "x1": -10, "top": 0, "bottom": 1}, page)  # 线框不过滤（表格识别要用）

