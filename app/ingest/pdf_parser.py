"""PDF → 章节树。

为什么用 pdfplumber 而不是 pypdf：PDF 里没有"这是标题"的标记，排版软件只是把标题画得更大、更粗。
pdfplumber 能拿到每个字符的字号和字体名，我们据此判断标题（试切记录见 docs/schema.md 第 3 节）。
"""
import re
from collections import Counter
from pathlib import Path

import pdfplumber

from app.ingest.models import Line, Section

TITRE = re.compile(r"^(Titre \d+)\s*:")
ANNEXE = re.compile(r"^(Annexe \d+\w*)\s*:")
ARTICLE = re.compile(r"^(Article \d+)\s*:")


# ---------- 1. 抽取：每行文字 + 字号 + 是否粗体 ----------

def clean_table(rows: list[list[str | None]]) -> list[list[str]]:
    """pdfplumber 的表格行里常夹着空单元格（合并单元格造成的），去掉空格子和空行。"""
    out = []
    for r in rows:
        cells = [re.sub(r"\s+", " ", c).strip() for c in r if c and c.strip()]
        if cells:
            out.append(cells)
    return out


# 两个字之间的空隙超过"字号 × 这个比例"才算词间空格。pdfplumber 默认用固定的 3pt：
# 有些 PDF 根本没有空格字符，词间只靠约 2.7pt 的空隙，于是整行粘成 DisciplineElectives(24ECTS)（cl-040~049）。
# 按字号的比例算：11pt 的字约 1.65pt；词内字距一般不到 0.1pt，不会被拆开。
# 但字距拉宽的标题（G U I D E）会被拆成单个字母，所以只在"这一页几乎没有空格字符"时才用：
# 正常排版的页面空格约占字母数的 19%–22%，出问题的页面低于 8%（全部 PDF 对比过，见学习库踩坑记录）
X_TOL_RATIO = 0.15
LOW_SPACE = 0.10


def lacks_spaces(page) -> bool:
    chars = [c for c in page.chars if c.get("upright", True)]
    letters = sum(c["text"].isalpha() for c in chars)
    return letters > 50 and sum(c["text"] == " " for c in chars) / letters < LOW_SPACE


def on_page(obj: dict, bbox: tuple[float, float, float, float]) -> bool:
    """对象中心是否落在页面范围内。

    排版时被裁掉的文字（出血区、拼版时画到页面外的内容）在 PDF 里还在，坐标落在页面外，人看不到，
    但 pdfplumber 照样抽出来。欢迎手册 cl-050 第 30 页的地址就在 x=-137 处，回答引用了也没法在原页找到。
    只判断字符，用中心点：压在页边上的字只要大半在页内就保留。
    线框不过滤：表格识别要用到它们，有些表格的边线画到了页面外（cl-097），去掉会认不出表格。
    """
    if obj.get("object_type") != "char":
        return True
    x0, top, x1, bottom = bbox
    cx, cy = (obj["x0"] + obj["x1"]) / 2, (obj["top"] + obj["bottom"]) / 2
    return x0 <= cx <= x1 and top <= cy <= bottom


def visible(page):
    """去掉页面外的字，再去掉伪粗体的重复字。"""
    bbox = page.bbox
    return page.filter(lambda o: on_page(o, bbox)).dedupe_chars(tolerance=1)


def page_text_lines(page) -> list[dict]:
    """一页的文字行（带字符）。

    - 先去掉页面外的字（见 on_page）
    - dedupe_chars：伪粗体把同一个字在同一位置画两遍，不去重会抽成 CChhaalllleennggeess
    - 页面几乎没有空格字符时，才按字号比例判断词间空格（见 X_TOL_RATIO）
    - 只对直立的字用按字号比例的空格判断：旋转的字（图里的竖排标签）坐标方向不同，用比例会拆成一个个字母，
      所以旋转的字仍按默认规则抽，再按行的位置合并回来
    """
    page = visible(page)
    if not lacks_spaces(page):
        return page.extract_text_lines(return_chars=True)
    upright = page.filter(lambda o: o.get("object_type") != "char" or o.get("upright", True))
    rotated = page.filter(lambda o: o.get("object_type") == "char" and not o.get("upright", True))
    lines = upright.extract_text_lines(return_chars=True, x_tolerance_ratio=X_TOL_RATIO)
    if rotated.chars:
        lines += rotated.extract_text_lines(return_chars=True)
        lines.sort(key=lambda ln: (round(ln["top"]), ln["x0"]))
    return lines


def extract_lines(path: Path) -> list[Line]:
    lines = []
    with pdfplumber.open(path) as pdf:
        for page_no, page in enumerate(pdf.pages, start=1):
            # 至少 3 行 3 列才算表格；表格区域里的文字不按普通行读，整张表在第一次碰到时放一个占位行
            dedup = visible(page)
            kw = {"x_tolerance_ratio": X_TOL_RATIO} if lacks_spaces(dedup) else {}
            tables = [(t.bbox, clean_table(t.extract(**kw))) for t in dedup.find_tables()]
            tables = [(b, rows) for b, rows in tables if len(rows) >= 3 and max(map(len, rows)) >= 3]
            placed = set()
            for ln in page_text_lines(page):
                chars = [c for c in ln["chars"] if c["text"].strip()]
                text = ln["text"].strip()
                if not chars or not text:
                    continue
                mid = (ln["top"] + ln["bottom"]) / 2
                hit = next((i for i, (b, _) in enumerate(tables) if b[1] <= mid <= b[3]), None)
                if hit is not None:
                    if hit not in placed:
                        placed.add(hit)
                        lines.append(Line(page=page_no, text="[table]", table=tables[hit][1]))
                    continue
                size = Counter(round(c["size"], 1) for c in chars).most_common(1)[0][0]
                bold = sum("Bold" in c["fontname"] for c in chars) / len(chars) > 0.8
                lines.append(Line(page=page_no, text=text, size=size, bold=bold))
    return lines


# ---------- 2. 去页眉页脚：按出现频率 ----------

def _key(text: str) -> str:
    """数字换成 #，让 '9/19' 和 '10/19' 算同一行。"""
    return re.sub(r"\d+", "#", text.strip())


EDGE = 2  # 页眉页脚只看每页开头 2 行和末尾 2 行


def _edge_lines(lines: list[Line]) -> dict[int, list[Line]]:
    """每页的开头和末尾几行。只在这些位置找页眉页脚：
    否则"Semestre 5""Semestre 6"这种只差数字的正文行，换成 # 以后也会被当成页眉误删。"""
    by_page: dict[int, list[Line]] = {}
    for ln in lines:
        by_page.setdefault(ln.page, []).append(ln)
    return {p: ls[:EDGE] + ls[-EDGE:] for p, ls in by_page.items()}


def repeated_keys(lines: list[Line], min_ratio: float = 0.5) -> set[str]:
    """在一半以上页面的开头或末尾都出现的行，就是页眉页脚。页数太少（<3）时不判断，避免误删。"""
    edges = _edge_lines(lines)
    if len(edges) < 3:
        return set()
    seen = Counter()
    for ls in edges.values():
        for k in {_key(ln.text) for ln in ls}:
            seen[k] += 1
    return {k for k, n in seen.items() if n / len(edges) > min_ratio}


def strip_headers(lines: list[Line]) -> list[Line]:
    text_lines = [ln for ln in lines if not ln.table]
    rep = repeated_keys(text_lines)
    edge_ids = {id(ln) for ls in _edge_lines(text_lines).values() for ln in ls}
    return [ln for ln in lines if ln.table or id(ln) not in edge_ids or _key(ln.text) not in rep]


# ---------- 3. 判断标题：粗体 + 字号 ----------

def body_size(lines: list[Line]) -> float:
    """正文字号 = 按字数加权最常见的字号。"""
    counts = Counter()
    for ln in lines:
        counts[ln.size] += len(ln.text)
    return counts.most_common(1)[0][0] if counts else 0.0


def heading_levels(lines: list[Line]) -> dict[float, int]:
    """粗体标题行里，最大的字号是 1 级标题，其余不小于正文的字号是 2 级。
    排在最前面、却只出现在一页上的大字号（封面大标题、信息图）先去掉，不让它决定层级
    （欢迎手册的封面和第 4 页信息图曾被当成 1 级标题，把后面整本书都挂在下面）。"""
    body = body_size(lines)
    pages_per_size: dict[float, set[int]] = {}
    for ln in lines:
        if is_heading_candidate(ln) and ln.size >= body:
            pages_per_size.setdefault(ln.size, set()).add(ln.page)
    sizes = sorted(pages_per_size, reverse=True)
    doc_pages = len({ln.page for ln in lines})
    while doc_pages >= 3 and len(sizes) > 1 and len(pages_per_size[sizes[0]]) == 1:  # 短文档不判断
        sizes.pop(0)
    return {s: (1 if i == 0 else 2) for i, s in enumerate(sizes)}


def is_heading_candidate(ln: Line) -> bool:
    t = ln.text
    return (ln.bold and 2 < len(t) <= 120
            and not t.endswith((".", ";", ",")) and not t.startswith(("•", "-"))
            and len(re.findall(r"[^\W\d_]", t)) >= 2           # 至少 2 个字母：'2,200' 这种数字不是标题
            and not re.match(r"(https?://|www\.)", t))          # 网址不是标题


# ---------- 4. 组装章节树 ----------

def _slug(text: str) -> str:
    s = re.sub(r"[^\w]+", "-", text.lower()).strip("-")
    return s[:40] or "x"


def build_sections(doc_id: str, title: str, lines: list[Line]) -> list[Section]:
    lines = strip_headers(lines)
    levels = heading_levels(lines)
    root = Section(f"{doc_id}#root", doc_id, None, 0, "root", title, [title], page_start=1)
    sections, used_ids = [root], {root.section_id}
    current, level1 = root, None
    last_heading_size = None

    def new_section(level: int, kind: str, heading: str, number: str | None, page: int) -> Section:
        nonlocal current, level1
        parent = root if level == 1 or level1 is None else level1
        sid = f"{parent.section_id.split('#')[1] + '/' if parent is not root else ''}{_slug(number or heading)}"
        sid = f"{doc_id}#{sid}"
        while sid in used_ids:                      # 同名小标题加序号，保证 id 唯一
            sid += "-2"
        used_ids.add(sid)
        sec = Section(sid, doc_id, parent.section_id, level, kind, heading,
                      parent.path + [heading], number=number, page_start=page, page_end=page)
        sections.append(sec)
        current = sec
        if level == 1:
            level1 = sec
        return sec

    for ln in lines:
        if ln.table:                                 # 表格：每一行写成"表头: 值 | …"，切 chunk 时一行一块
            header, *body = ln.table
            prev = current
            sec = new_section(2, "table", "Tableau : " + " / ".join(header), None, ln.page)
            sec.text = [" | ".join(f"{h}: {v}" for h, v in zip(header, row)) for row in body]
            current = prev                           # 表格后面的正文仍属于原来的章节
            continue
        m_t, m_a, m_art = TITRE.match(ln.text), ANNEXE.match(ln.text), ARTICLE.match(ln.text)
        if is_heading_candidate(ln) and (m_t or m_a):
            new_section(1, "titre" if m_t else "annex", ln.text, (m_t or m_a).group(1), ln.page)
        elif is_heading_candidate(ln) and m_art:
            new_section(2, "article", ln.text, m_art.group(1), ln.page)
        elif is_heading_candidate(ln) and ln.size in levels:
            # 一个标题折成两行（欢迎手册的 "Preparing" / "your arrival"）：同页、同字号、中间没有正文 → 合并。
            # 以冒号结尾的是标签式小标题（"L3 et M1 Mathématique :"），不合并
            if (current.kind == "heading" and not current.text and current.page_start == ln.page
                    and last_heading_size == ln.size and not ln.text.endswith(":")
                    and not current.heading.endswith(":")):
                current.heading = f"{current.heading} {ln.text}"
                current.path[-1] = current.heading
            else:
                new_section(levels[ln.size], "heading", ln.text, None, ln.page)
            last_heading_size = ln.size
        else:
            current.text.append(ln.text)
            current.page_end = ln.page
    return collapse_figures(sections)


def collapse_figures(sections: list[Section], short: int = 20, ratio: float = 0.5) -> list[Section]:
    """流程图类附件：一半以上的行都很短（比如 'École'、'Centrale'），说明是图里的碎片。
    把它下面的子标题并回附件本身，整体标成 figure，不再往下拆。"""
    result = []
    for sec in sections:
        if sec.kind != "annex":
            if not any(sec.parent_id == f.section_id for f in result if f.kind == "figure"):
                result.append(sec)
            continue
        children = [s for s in sections if s.parent_id == sec.section_id]
        all_lines = sec.text + [c.heading for c in children] + [t for c in children for t in c.text]
        if all_lines and sum(len(t) < short for t in all_lines) / len(all_lines) > ratio:
            sec.kind, sec.text = "figure", all_lines
            sec.page_end = max([sec.page_end or 0] + [c.page_end or 0 for c in children])
        result.append(sec)
    return result


def parse_pdf(doc_id: str, title: str, path: Path, skip_pages: set[int] = frozenset()) -> list[Section]:
    """skip_pages：整页跳过（例如含个人联系方式的页，见 app/ingest/privacy.py）。"""
    lines = [ln for ln in extract_lines(path) if ln.page not in skip_pages]
    return build_sections(doc_id, title, lines)
