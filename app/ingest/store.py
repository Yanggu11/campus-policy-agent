"""把解析结果写进 PostgreSQL（表结构见 db/init.sql）。

同一份文档重复入库是安全的：先删掉旧的版本（章节和 chunk 跟着级联删除），再整份重写。
"""
import hashlib
import re
from datetime import date

import psycopg
from psycopg.types.json import Jsonb

from app.ingest.manifest import DocRecord
from app.ingest.models import Chunk, Section

VALIDITY = {"active", "archived", "unknown"}


def doc_kind(rec: DocRecord) -> str:
    """按类型和标题粗分文档种类。v0.1 够用，以后可以在 manifest 里加一列手工指定。"""
    t = rec.title.lower()
    if rec.type == "html":
        return "webpage"
    if rec.type == "pptx":
        return "slides"
    if re.search(r"r[èe]glement|regulation", t):
        return "regulation"
    if re.search(r"calend", t):
        return "calendar"
    if re.search(r"guide|livret|welcome", t):
        return "guide"
    if re.search(r"curriculum|programme|filière|master", t):
        return "handbook"
    return "other"


def _date(s: str) -> date | None:
    try:
        return date.fromisoformat(s) if s else None
    except ValueError:                      # manifest 里偶尔只有 '2026-07' 这种不完整日期
        return None


def write_document(conn: psycopg.Connection, rec: DocRecord,
                   sections: list[Section], chunks: list[Chunk]) -> None:
    with conn.transaction():
        # 别的文档可能把它当"另一种语言版本"或"旧版本"引用着，先断开引用，否则删不掉
        conn.execute("UPDATE document_version SET translation_of = NULL WHERE translation_of = %s", (rec.doc_id,))
        conn.execute("UPDATE document_version SET supersedes = NULL WHERE supersedes = %s", (rec.doc_id,))
        conn.execute("DELETE FROM document_version WHERE doc_id = %s", (rec.doc_id,))

        # v0.1：一份文档一个 family（family_id = doc_id）。同一文档的多个版本以后手工归并
        conn.execute(
            """INSERT INTO document_family (family_id, title, publisher, doc_kind)
               VALUES (%s, %s, %s, %s)
               ON CONFLICT (family_id) DO UPDATE SET title = EXCLUDED.title,
                   publisher = EXCLUDED.publisher, doc_kind = EXCLUDED.doc_kind""",
            (rec.doc_id, rec.title, rec.publisher or None, doc_kind(rec)),
        )
        conn.execute(
            """INSERT INTO document_version (doc_id, family_id, lang, version_label, effective_from,
                   validity, access, source_url, local_path, sha256, fetched_at)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
            (rec.doc_id, rec.doc_id, rec.lang, rec.version or None, _date(rec.effective_date),
             rec.validity if rec.validity in VALIDITY else "unknown", rec.access, rec.url,
             rec.local_path, rec.sha256, _date(rec.downloaded_at)),
        )
        with conn.cursor() as cur:
            cur.executemany(        # sections 的顺序是先父后子，外键不会出错
                """INSERT INTO section (section_id, doc_id, parent_id, level, kind, number, heading,
                       path, page_start, page_end) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                [(s.section_id, s.doc_id, s.parent_id, s.level, s.kind, s.number, s.heading,
                  s.path, s.page_start, s.page_end) for s in sections],
            )
            cur.executemany(
                """INSERT INTO chunk (chunk_id, section_id, seq, text, lang, char_count, scope, content_hash)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
                [(c.chunk_id, c.section_id, c.seq, c.text, c.lang, c.char_count, Jsonb({}),
                  hashlib.sha256(c.text.encode()).hexdigest()) for c in chunks],
            )


def link_translations(conn: psycopg.Connection, records: list[DocRecord]) -> int:
    """两种语言版本都已入库时，才写 translation_of。返回连上的数量。"""
    n = 0
    with conn.transaction():
        for r in records:
            if r.pair_id:
                cur = conn.execute(
                    """UPDATE document_version SET translation_of = %s
                       WHERE doc_id = %s AND EXISTS (SELECT 1 FROM document_version WHERE doc_id = %s)""",
                    (r.pair_id, r.doc_id, r.pair_id),
                )
                n += cur.rowcount
    return n
