"""网页 → 章节树。

两个站点的结构不同：主站用 h1–h3，而且同一个标题会渲染两次（适配手机）；学生站点每个折叠面板是一个 h4。
统一做法：按 h1–h4 切；连续重复的标题只留一个；站点里一半以上页面都有的文字块当模板去掉（和 PDF 去页眉同一个思路）。
"""
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

from bs4 import BeautifulSoup

from app.ingest.models import Section

HEADINGS = {"h1": 1, "h2": 1, "h3": 2, "h4": 2}
BLOCKS = {"p", "li", "td", "th", "h1", "h2", "h3", "h4", "h5", "dt", "dd", "blockquote"}


def page_blocks(html: str) -> list[tuple[str, str]]:
    """取正文区域里最外层的文字块：[(标签, 文字), …]。"""
    soup = BeautifulSoup(html, "html.parser")
    body = soup.body or soup
    main = soup.find("main")
    # 有的页面 <main> 提前闭合，正文落在外面（主站法语版"Venir étudier"只剩 67 个字符）。
    # main 里的字不到整页 30% 时，退回用 body；多出来的导航靠 nav/footer 删除和站点模板过滤清掉。
    if main is None or len(main.get_text(strip=True)) < 0.3 * len(body.get_text(strip=True)):
        main = body
    for t in main.find_all(["script", "style", "nav", "footer", "aside", "form", "noscript"]):
        t.decompose()
    # 有的页面 HTML 不规范：一个没闭合的 <p> 把整页都包了进去（学生站点法语版 Scolarité 就是这样）。
    # 所以里面还含标题的块只当"容器"，不取它的整段文字，继续往里拆。
    containers = {id(el) for el in main.find_all(BLOCKS - set(HEADINGS)) if el.find(list(HEADINGS))}

    def inside_text_block(el) -> bool:
        return el.find_parent(lambda t: t.name in BLOCKS - set(HEADINGS) and id(t) not in containers) is not None

    blocks = []
    for el in main.find_all(BLOCKS):
        if id(el) in containers or (el.name not in HEADINGS and inside_text_block(el)):
            continue                                     # 容器本身，或已被外层文字块包含
        text = re.sub(r"\s+", " ", el.get_text(" ", strip=True))
        if text:
            blocks.append((el.name, text))
    return blocks


def boilerplate(pages: dict[str, list[tuple[str, str]]], min_ratio: float = 0.5) -> set[str]:
    """同一站点里，在一半以上页面都出现的非标题文字块 = 模板（导航、页脚链接）。页面少于 4 个不判断。"""
    if len(pages) < 4:
        return set()
    seen = Counter()
    for blocks in pages.values():
        for text in {t for tag, t in blocks if tag not in HEADINGS}:
            seen[text] += 1
    return {t for t, n in seen.items() if n / len(pages) > min_ratio}


def site_of(url: str) -> str:
    return urlparse(url).netloc


def heading_levels(blocks: list[tuple[str, str]]) -> dict[str, int]:
    """这一页实际用到的标题标签里，最高的一级算 1 级，其余算 2 级。
    学生站点只用 h4，所以 h4 是 1 级；主站 h2 + h3，h2 是 1 级、h3 是 2 级。"""
    used = sorted({tag for tag, _ in blocks if tag in HEADINGS})
    return {tag: (1 if i == 0 else 2) for i, tag in enumerate(used)}


def build_sections(doc_id: str, title: str, blocks: list[tuple[str, str]], skip: set[str]) -> list[Section]:
    root = Section(f"{doc_id}#root", doc_id, None, 0, "root", title, [title])
    levels = heading_levels(blocks)
    sections, current, level1, last_heading = [root], root, None, None
    for tag, text in blocks:
        if tag in HEADINGS:
            if text == last_heading:                     # 主站同一标题渲染两次
                continue
            last_heading = text
            level = levels[tag] if level1 else 1
            parent = root if level == 1 else level1
            sid = f"{doc_id}#h{len(sections)}"
            current = Section(sid, doc_id, parent.section_id, level, "heading", text, parent.path + [text])
            sections.append(current)
            if level == 1:
                level1 = current
        elif text not in skip:
            current.text.append(text)
    return sections


def parse_html(doc_id: str, title: str, path: Path, skip: set[str]) -> list[Section]:
    return build_sections(doc_id, title, page_blocks(path.read_text(encoding="utf-8")), skip)
