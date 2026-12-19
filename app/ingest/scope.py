"""根据章节与单页中的校区标识推断 chunk.scope。"""
from __future__ import annotations

from app.campuses import campuses_in_text
from app.ingest.models import Section


def section_campus_scopes(sections: list[Section]) -> dict[str, str | None]:
    """标题明确限定校区时直接使用。分栏版块可以继承同页唯一校区。

    普通章节中出现的地址可能只是交通或联络信息，不能据此排除其他校区。
    跨校区内容始终保留，跨页章节不能继承首页的标记。
    """
    direct: dict[str, list[str]] = {}
    page_campuses: dict[int, set[str]] = {}
    for s in sections:
        names = campuses_in_text(" ".join([s.heading, *s.path, *s.text]))
        headings = campuses_in_text(" ".join([s.heading, *s.path]))
        direct[s.section_id] = names if s.layout_block or headings or len(names) > 1 else []
        if s.page_start is not None and s.page_start == s.page_end:
            page_campuses.setdefault(s.page_start, set()).update(names)

    result: dict[str, str | None] = {}
    for s in sections:
        names = direct[s.section_id]
        if not names and s.layout_block and s.page_start is not None and s.page_start == s.page_end:
            names = list(page_campuses.get(s.page_start, ()))
        result[s.section_id] = names[0] if len(names) == 1 else None
    return result


def chunk_scope(campus: str | None) -> dict:
    return {"campus": [campus]} if campus else {}
