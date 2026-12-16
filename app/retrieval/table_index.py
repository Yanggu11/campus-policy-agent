"""表格块的检索表示：供 BM25 建索引、新文档向量入库和选择性表格向量刷新共用。

只改变表格块（section.kind = 'table'）的检索文本，不修改数据库里的 chunk.text 原文、
章节路径或引用编号，避免破坏引用核查与原文展示。

结构化元数据按通用规则提取：
1. 去掉解析阶段可能误挂在表格前的上级段落标题前缀（[上级标题 › ...]）；
2. 补齐文档族标题（document_family.title）和学年（将 2025-26 同步展开为 2025-26 2025-2026）；
3. 对多列表格（含 `|` 列分隔符），按 chunk 顺序识别跨列分组小标题行（如 AUTUMN SEMESTER / SPRING SEMESTER），
   向下继承给紧随其后的多列数据行。
"""
from __future__ import annotations

import re

import psycopg

_PREFIX_RE = re.compile(r"^\[[^\]]*\]\s*")
_AY_SHORT_RE = re.compile(r"^(\d{4})-(\d{2})$")
_GROUP_CHARS_RE = re.compile(r"[A-Za-zÀ-ÿ\u4e00-\u9fff]{2,}")


def strip_chunk_prefix(text: str) -> str:
    """去掉 chunk 开头形如 `[标题 › 小节] ` 的路径前缀，仅用于构造表格检索文本。"""
    return _PREFIX_RE.sub("", text or "", count=1).strip()


def academic_year_tokens(academic_year: str | None) -> str:
    """将标准短学年（如 2025-26）同时展开为长形式（2025-26 2025-2026），方便中英法查询匹配。"""
    ay = (academic_year or "").strip()
    if not ay:
        return ""
    m = _AY_SHORT_RE.match(ay)
    if not m:
        return ay
    start_year = int(m.group(1))
    return f"{ay} {start_year}-{start_year + 1}"


def detect_table_group_headers(rows: list[tuple[str, int, str]]) -> dict[str, str]:
    """在同一个表格节内按 seq 顺序检测跨列分组小标题，返回 {chunk_id: group_header}。

    仅对包含多列数据行（正文含 `|`）的表格生效：单列键值表不传播分组标题。
    无 `|` 且去掉可能的 `列名: ` 前缀后长度在 2~60、包含字母或汉字的行视为当前分组小标题，
    向下作用于后续含 `|` 的数据行，直到遇到下一个分组小标题。
    """
    ordered = sorted(rows, key=lambda r: (r[1], r[0]))
    bodies = [(cid, strip_chunk_prefix(text)) for cid, _, text in ordered]
    if not any("|" in body for _, body in bodies):
        return {}

    groups: dict[str, str] = {}
    cur_group = ""
    for cid, body in bodies:
        if "|" in body:
            if cur_group:
                groups[cid] = cur_group
            continue
        val = body.split(":", 1)[-1].strip() if ":" in body else body
        if 2 <= len(val) <= 60 and _GROUP_CHARS_RE.search(val):
            cur_group = val
    return groups


def format_table_index_text(
    raw_text: str,
    *,
    title: str | None,
    academic_year: str | None,
    group_header: str = "",
) -> str:
    """构造单个表格块的检索文本（不修改 chunk.text 原文）。"""
    parts = [
        p
        for p in (
            (title or "").strip(),
            academic_year_tokens(academic_year),
            (group_header or "").strip(),
        )
        if p
    ]
    body = strip_chunk_prefix(raw_text)
    if not parts:
        return body
    return f"[{' | '.join(parts)}] {body}" if body else f"[{' | '.join(parts)}]"


def build_table_index_texts(
    conn: psycopg.Connection,
    *,
    include_private: bool = True,
    chunk_ids: list[str] | None = None,
    doc_ids: list[str] | None = None,
) -> dict[str, str]:
    """读取数据库中的表格块并生成统一检索文本 {chunk_id: index_text}。

    当只指定部分 chunk_ids（如增量补算向量）时，仍会完整读取所属表格节的全部行，
    以确保分组小标题继承结果与整表刷新、BM25 建索引完全一致。
    """
    if chunk_ids is not None and not chunk_ids:
        return {}
    if doc_ids is not None and not doc_ids:
        return {}

    clauses = ["s.kind = 'table'"]
    params: list[object] = []
    if not include_private:
        clauses.append("v.access = 'public'")
    if doc_ids is not None:
        clauses.append("s.doc_id = ANY(%s)")
        params.append(list(doc_ids))
    if chunk_ids is not None:
        clauses.append(
            "c.section_id IN (SELECT DISTINCT section_id FROM chunk WHERE chunk_id = ANY(%s))"
        )
        params.append(list(chunk_ids))

    sql = (
        "SELECT c.chunk_id, c.section_id, c.seq, c.text, f.title, v.academic_year "
        "FROM chunk c "
        "JOIN section s ON s.section_id = c.section_id "
        "JOIN document_version v ON v.doc_id = s.doc_id "
        "JOIN document_family f ON f.family_id = v.family_id "
        f"WHERE {' AND '.join(clauses)} "
        "ORDER BY c.section_id, c.seq, c.chunk_id"
    )
    rows = conn.execute(sql, params).fetchall()

    by_section: dict[str, list[tuple[str, int, str, str | None, str | None]]] = {}
    for cid, sid, seq, text, title, ay in rows:
        by_section.setdefault(sid, []).append((cid, seq, text, title, ay))

    wanted = set(chunk_ids) if chunk_ids is not None else None
    out: dict[str, str] = {}
    for sec_rows in by_section.values():
        groups = detect_table_group_headers([(cid, seq, text) for cid, seq, text, _, _ in sec_rows])
        for cid, _, text, title, ay in sec_rows:
            if wanted is not None and cid not in wanted:
                continue
            out[cid] = format_table_index_text(
                text,
                title=title,
                academic_year=ay,
                group_header=groups.get(cid, ""),
            )
    return out
