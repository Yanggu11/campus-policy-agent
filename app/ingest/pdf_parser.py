"""PDF → 章节树。

为什么用 pdfplumber 而不是 pypdf：PDF 里没有"这是标题"的标记，排版软件只是把标题画得更大、更粗。
pdfplumber 能拿到每个字符的字号和字体名，我们据此判断标题（试切记录见 docs/schema.md 第 3 节）。
"""
import re
from collections import Counter
from pathlib import Path

import pdfplumber
import pdfplumber.utils as pdfplumber_utils

from app.ingest.models import Line, Section

TITRE = re.compile(r"^(Titre \d+)\s*:")
ANNEXE = re.compile(r"^(Annexe \d+\w*)\s*:")
ARTICLE = re.compile(r"^(Article \d+)\s*:")


# ---------- 1. 抽取：每行文字 + 字号 + 是否粗体 ----------

def clean_table(rows: list[list[str | None]]) -> list[list[str]]:
    """规范化 pdfplumber 的表格二维数组，保留列位置，不逐行删除空单元格。

    规则：
    1. 单元格空白折叠、首尾去空，None 视为空串；
    2. 表格按最宽行补空串，避免参差行错位（不截断末列）；
    3. 只裁掉最外侧所有行都为空的列（常见为 pdfplumber 表格边框带出的尾随空列）；
       中间空列、中间空值、合并单元格留下的空单元格全部保留原位；
    4. 去掉整行都为空的空行，但保留只填第一列的分组行（如 AUTUMN/SPRING SEMESTER）。
    """
    normalized: list[list[str]] = [
        [re.sub(r"\s+", " ", c).strip() if c is not None else "" for c in row]
        for row in rows
    ]
    if not normalized:
        return []
    width = max((len(r) for r in normalized), default=0)
    if width == 0:
        return []
    normalized = [r + [""] * (width - len(r)) for r in normalized]

    def _empty_col(ci: int) -> bool:
        return all(r[ci] == "" for r in normalized)

    left, right = 0, width
    while left < right and _empty_col(left):
        left += 1
    while right > left and _empty_col(right - 1):
        right -= 1
    if left >= right:
        return []
    normalized = [r[left:right] for r in normalized]
    return [r for r in normalized if any(c for c in r)]


def _table_header_labels(header: list[str], width: int) -> list[str]:
    """补齐缺列，并给空白表头生成稳定占位列名（保留列顺序，不伪造学院名）。"""
    return [header[i] if i < len(header) and header[i] else f"列{i + 1}" for i in range(width)]


def _table_row_text(labels: list[str], row: list[str]) -> str:
    """按列索引配对标签和单元格；空值不输出，但不会造成后续列错配或末列丢失。"""
    pairs = []
    for i, label in enumerate(labels):
        value = row[i] if i < len(row) else ""
        if value:
            pairs.append(f"{label}: {value}")
    return " | ".join(pairs)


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


def _dedupe_line_chars(chars: list[dict]) -> list[dict]:
    """去掉伪粗体造成的同位置重复字符，保留可重建文本的原始坐标。"""
    seen: set[tuple[float, float, str]] = set()
    out: list[dict] = []
    for c in sorted(chars, key=lambda c: (round(c["x0"], 1), round(c["x1"], 1), c["text"])):
        if not c["text"].strip():
            continue
        k = (round(c["x0"], 1), round(c["x1"], 1), c["text"])
        if k in seen:
            continue
        seen.add(k)
        out.append(c)
    return out


def _fragment_line(chars: list[dict], text_kwargs: dict) -> dict | None:
    cs = _dedupe_line_chars(chars)
    if not cs:
        return None
    text = re.sub(r"\s+", " ", pdfplumber_utils.extract_text(cs, **text_kwargs)).strip()
    if not text:
        return None
    return {
        "text": text,
        "x0": min(c["x0"] for c in cs), "x1": max(c["x1"] for c in cs),
        "top": min(c["top"] for c in cs), "bottom": max(c["bottom"] for c in cs),
        "chars": cs,
    }


def _is_block_poster_layout(page) -> bool:
    """判断页面是否为多版块双栏海报/信息图版式。

    通用版面特征：页面大面积为大矩形版块（左右各至少 2 个、合计覆盖页面至少一半），
    才启用分栏块状聚合；普通正文双栏/表格页不走这条路径，保持原有解析行为。
    """
    area = page.width * page.height
    if area <= 0:
        return False
    boxes = []
    total = 0.0
    for r in page.rects:
        w, h = r["x1"] - r["x0"], r["bottom"] - r["top"]
        if w >= 0.2 * page.width and h >= 0.08 * page.height:
            boxes.append(r)
            total += min(area, w * h)
    if len(boxes) < 4 or total / area < 0.5:
        return False
    mid = page.width / 2
    left = sum(1 for r in boxes if (r["x0"] + r["x1"]) / 2 < mid)
    return left >= 2 and len(boxes) - left >= 2


def _detect_two_column_gutter(page, lines: list[dict]) -> tuple[int, float] | None:
    """检测双栏版面的垂直分栏中线。

    只在页面中间 30%–70% 横向范围内找一条贯穿多行的明显空白带；至少 4 行同时在该处
    分成左右两簇、且整页左右两栏都有实质文字时才认定双栏，避免单栏文档的普通大空格误切。
    """
    if len(lines) < 6:
        return None
    width = page.width
    min_gap = max(8.0, width * 0.015)
    best_n, best_gx = 0, None
    for gx in range(int(width * 0.3), int(width * 0.7) + 1):
        n = 0
        for ln in lines:
            cs = sorted([c for c in ln["chars"] if c["text"].strip()], key=lambda c: c["x0"])
            left = [c for c in cs if (c["x0"] + c["x1"]) / 2 < gx]
            right = [c for c in cs if (c["x0"] + c["x1"]) / 2 >= gx]
            if left and right and min(c["x0"] for c in right) - max(c["x1"] for c in left) >= min_gap:
                n += 1
        if n > best_n:
            best_n, best_gx = n, gx
    if best_n < 4 or best_gx is None:
        return None
    left_chars = right_chars = 0
    left_lines = right_lines = 0
    for ln in lines:
        cs = [c for c in ln["chars"] if c["text"].strip()]
        if not cs:
            continue
        lc = sum(1 for c in cs if (c["x0"] + c["x1"]) / 2 < best_gx)
        rc = len(cs) - lc
        left_chars += lc
        right_chars += rc
        if lc >= 2:
            left_lines += 1
        if rc >= 2:
            right_lines += 1
    if left_chars < 100 or right_chars < 100 or left_lines < 3 or right_lines < 3:
        return None
    # 两栏文字必须实际贴着中线排布：分别统计仅左侧、仅右侧且靠近中线的行。横向多卡片版面
    # （如四列幻灯片）检测到的中线只是卡片间空隙，两侧贴近中线的整行很少，不是双栏文本版式。
    near = width * 0.12
    left_anchored = right_anchored = 0
    for ln in lines:
        ns = [c for c in ln["chars"] if c["text"].strip()]
        left_ns = [c for c in ns if (c["x0"] + c["x1"]) / 2 < best_gx]
        right_ns = [c for c in ns if (c["x0"] + c["x1"]) / 2 >= best_gx]
        if left_ns and not right_ns and max(c["x1"] for c in left_ns) >= best_gx - near:
            left_anchored += 1
        if right_ns and not left_ns and min(c["x0"] for c in right_ns) <= best_gx + near:
            right_anchored += 1
    if left_anchored < 4 or right_anchored < 4:
        return None
    return best_n, float(best_gx)


def _has_table_grid_across_gutter(page, gutter: float) -> bool:
    """中线被多条横线/细长矩形跨过时是表格或时间表网格，不是可拆成两栏的版块海报。"""
    ys: set[int] = set()
    for ln in list(page.lines) + list(page.rects):
        w = ln["x1"] - ln["x0"]
        h = ln["bottom"] - ln["top"]
        if w > 0 and h <= 4 and ln["x0"] < gutter - 2 and ln["x1"] > gutter + 2:
            ys.add(round((ln["top"] + ln["bottom"]) / 2 / 3))
    return len(ys) >= 2


def _split_multicolumn_lines(page, lines: list[dict]) -> list[dict]:
    """双栏海报/公告按栏切分并恢复阅读顺序：标题→通栏元素→左栏→右栏。

    同一视觉行中被 pdfplumber 合并的左右栏文字按分栏中线拆成两条独立行；真正跨栏的连续
    文本行保留为通栏锚点。标题区（首个通栏锚点以上、栏外）不标 column，交给普通标题逻辑；
    其余栏内行标记 L/R，跨栏行标记 F，供 build_sections 按栏内版块聚合，避免逐条粗体
    被当成标题拆散同一流程。
    """
    if not _is_block_poster_layout(page):
        return lines
    detected = _detect_two_column_gutter(page, lines)
    if detected is None:
        return lines
    _, gutter = detected
    if _has_table_grid_across_gutter(page, gutter):
        return lines
    width = page.width
    min_gap = max(8.0, width * 0.015)
    text_kwargs = {"x_tolerance_ratio": X_TOL_RATIO} if lacks_spaces(page) else {"x_tolerance": 1}
    items: list[tuple[str, dict]] = []
    for ln in lines:
        chars = sorted(ln["chars"], key=lambda c: c["x0"])
        nonspace = [c for c in chars if c["text"].strip()]
        left = [c for c in chars if (c["x0"] + c["x1"]) / 2 < gutter]
        right = [c for c in chars if (c["x0"] + c["x1"]) / 2 >= gutter]
        left_ns = [c for c in nonspace if (c["x0"] + c["x1"]) / 2 < gutter]
        right_ns = [c for c in nonspace if (c["x0"] + c["x1"]) / 2 >= gutter]
        if left_ns and right_ns and min(c["x0"] for c in right_ns) - max(c["x1"] for c in left_ns) >= min_gap:
            fl = _fragment_line(left, text_kwargs)
            fr = _fragment_line(right, text_kwargs)
            if fl:
                items.append(("L", fl))
            if fr:
                items.append(("R", fr))
        elif not left_ns and not right_ns:
            items.append(("F", {k: ln[k] for k in ("text", "x0", "x1", "top", "bottom", "chars")}))
        elif left_ns and right_ns and len(left_ns) >= 3 and len(right_ns) >= 3 \
                and ln["x0"] < gutter - width * 0.12 and ln["x1"] > gutter + width * 0.12:
            # 跨越分栏中线且两侧都有实质文字：真正的通栏文本（如顶部须知/底部公告）
            items.append(("F", {k: ln[k] for k in ("text", "x0", "x1", "top", "bottom", "chars")}))
        else:
            # 仅少数标点/尾字越过中线，按多数文字所在栏归属，避免把栏内行误当通栏锚点
            col = "L" if len(left_ns) >= len(right_ns) else "R"
            items.append((col, {k: ln[k] for k in ("text", "x0", "x1", "top", "bottom", "chars")}))

    full_width = sorted([x for c, x in items if c == "F"], key=lambda x: x["top"])
    first_anchor_top = full_width[0]["top"] if full_width else float("-inf")
    ordered: list[dict] = []
    prev_top = -1e9
    anchors = full_width
    for anchor in anchors:
        for col in ("L", "R"):
            seg = sorted([x for c, x in items if c == col and prev_top <= x["top"] < anchor["top"]],
                         key=lambda x: (x["top"], x["x0"]))
            for x in seg:
                x["column"] = "L" if col == "L" else "R"
                ordered.append(x)
        a = dict(anchor)
        a["column"] = "F"
        ordered.append(a)
        prev_top = anchor["top"]
    for col in ("L", "R"):
        seg = sorted([x for c, x in items if c == col and x["top"] >= prev_top],
                     key=lambda x: (x["top"], x["x0"]))
        for x in seg:
            x["column"] = "L" if col == "L" else "R"
            ordered.append(x)
    # 首个通栏锚点以上的左侧标题不算栏内块，保留原文字并清除栏标记
    for x in ordered:
        if x["top"] < first_anchor_top:
            x["column"] = None
    return ordered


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
        lines = page.extract_text_lines(return_chars=True)
    else:
        upright = page.filter(lambda o: o.get("object_type") != "char" or o.get("upright", True))
        rotated = page.filter(lambda o: o.get("object_type") == "char" and not o.get("upright", True))
        lines = upright.extract_text_lines(return_chars=True, x_tolerance_ratio=X_TOL_RATIO)
        if rotated.chars:
            lines += rotated.extract_text_lines(return_chars=True)
            lines.sort(key=lambda ln: (round(ln["top"]), ln["x0"]))
    return _split_multicolumn_lines(page, lines)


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
                lines.append(Line(page=page_no, text=text, size=size, bold=bold,
                                   top=ln["top"], bottom=ln["bottom"], column=ln.get("column")))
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

    def _column_layout_items():
        """多栏页按版块聚合：同栏内垂直间隔明显大于普通行距时开新版块。"""
        body = body_size(lines) or 12.0
        block_gap = max(24.0, body * 2.7)
        buf: list[Line] = []

        def flush():
            blocks: list[list[Line]] = []
            cur: list[Line] = []
            prev: Line | None = None
            for x in buf:
                if prev is None or x.page != prev.page or x.column != prev.column or x.top - prev.bottom > block_gap:
                    if cur:
                        blocks.append(cur)
                    cur = [x]
                else:
                    cur.append(x)
                prev = x
            if cur:
                blocks.append(cur)
            return blocks

        for ln in lines:
            if ln.column in ("L", "R"):
                buf.append(ln)
            else:
                if buf:
                    for block in flush():
                        yield block
                    buf = []
                if ln.column == "F":
                    yield [ln]
                else:
                    yield ln
        if buf:
            for block in flush():
                yield block

    for item in _column_layout_items():
        if isinstance(item, list):
            first = item[0]
            if not is_heading_candidate(first) and current.page_start == first.page:
                # 版块间空白拉开的小字脚注/页脚（如 "*depuis un poste fixe"）不是新标题，
                # 归回上一节正文，避免被切成孤立的标题章节。
                current.text.extend(ln.text for ln in item)
                current.page_end = max(ln.page for ln in item)
                continue
            heading = re.sub(r"\s+", " ", first.text).strip()
            sec = new_section(2, "heading", heading, None, first.page)
            sec.layout_block = True
            # 标题行本身也在路径里；正文保留后续行（单行版块把该行同时保留为正文防丢引用）
            sec.text = [ln.text for ln in (item[1:] if len(item) > 1 else item)]
            sec.page_end = max(ln.page for ln in item)
            current = sec
            last_heading_size = None
            continue
        ln = item
        if ln.table:                                 # 表格：每一行写成"表头: 值 | …"，切 chunk 时一行一块
            header = list(ln.table[0])
            body = list(ln.table[1:])
            width = max([len(header)] + [len(r) for r in body])
            labels = _table_header_labels(header, width)
            prev = current
            sec = new_section(2, "table", "Tableau : " + " / ".join(labels), None, ln.page)
            # 按列位置配对（不 zip 截断；空值列省略，但保留其位置对应的其他列）
            sec.text = [_table_row_text(labels, row) for row in body]
            sec.text = [row for row in sec.text if row]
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
