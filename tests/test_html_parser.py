from app.ingest.html_parser import boilerplate, build_sections, page_blocks

ACCORDION = """<html><body><main>
<p>Catégorie précédente</p>
<div><h4>La CVEC</h4><div><p>La CVEC coûte 105 €.</p></div></div>
<div><h4>Le certificat</h4><div><p>Il se télécharge dans l'ENT.</p></div></div>
<nav>menu</nav></main></body></html>"""

# 学生站点法语页的真实情况：一个没闭合的 <p> 把整页都包了进去
UNCLOSED_P = """<html><body><main><p>Intro
<div><h4>La CVEC</h4><div><p>La CVEC coûte 105 €.</p></div></div>
</main></body></html>"""


MAIN_CLOSED_EARLY = """<html><body><main><p>Fil d'Ariane</p></main>
<div><h2>Venir étudier</h2><p>Les étudiants internationaux peuvent candidater en ligne avant le 1er mars.</p>
<p>Le logement est proposé par le CROUS selon les places disponibles.</p></div></body></html>"""


def test_falls_back_to_body_when_main_is_nearly_empty():
    blocks = page_blocks(MAIN_CLOSED_EARLY)
    assert ("h2", "Venir étudier") in blocks


def test_blocks_keep_document_order_and_drop_nav():
    blocks = page_blocks(ACCORDION)
    assert ("h4", "La CVEC") in blocks
    assert blocks.index(("h4", "La CVEC")) < blocks.index(("p", "La CVEC coûte 105 €."))
    assert all("menu" not in t for _, t in blocks)


def test_unclosed_p_does_not_swallow_headings():
    blocks = page_blocks(UNCLOSED_P)
    assert blocks.index(("h4", "La CVEC")) < blocks.index(("p", "La CVEC coûte 105 €."))


def test_h4_only_page_gives_sibling_sections():
    secs = build_sections("cl-x", "Scolarité", page_blocks(ACCORDION), skip=set())
    cvec, cert = (s for s in secs if s.kind == "heading")
    assert cvec.level == cert.level == 1                 # 只有 h4 时，h4 就是 1 级，互为兄弟
    assert cvec.text == ["La CVEC coûte 105 €."]


def test_duplicate_heading_rendered_twice_is_merged():
    blocks = [("h2", "Applying"), ("h3", "Applying"), ("p", "Texte.")]
    secs = build_sections("cl-x", "Doc", blocks, skip=set())
    assert [s.heading for s in secs if s.kind == "heading"] == ["Applying"]


def test_site_boilerplate_needs_majority_of_pages():
    pages = {f"p{i}": [("p", "Practical information"), ("p", f"unique {i}")] for i in range(4)}
    assert boilerplate(pages) == {"Practical information"}
    assert boilerplate(dict(list(pages.items())[:3])) == set()   # 少于 4 页不判断
