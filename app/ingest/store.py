"""把解析结果写进 PostgreSQL（表结构见 db/init.sql）。

同一份文档重复入库是安全的：document_version 那一行只更新内容字段，章节和 chunk 删掉重写；
版本字段由 app.versions 按 versions.csv 写入，重新入库不会丢。
"""
import hashlib
import re
from datetime import date

import psycopg
from psycopg.types.json import Jsonb

from app.ingest.manifest import DocRecord
from app.ingest.models import Chunk, Section
from app.ingest.scope import chunk_scope, section_campus_scopes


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
    """写一份文档的内容。版本字段（族、翻译、学年、日期、状态、取代关系）不在这里写，由 app.versions 按 versions.csv 写入，
    所以重新入库不会丢版本关系（docs/version-chain.md 第 5 节）。"""
    with conn.transaction():
        exists = conn.execute("SELECT 1 FROM document_version WHERE doc_id = %s", (rec.doc_id,)).fetchone()
        if not exists:
            # 新文档先自成一族占位，跑 app.versions apply 时再归到正确的族
            conn.execute(
                """INSERT INTO document_family (family_id, title, publisher, doc_kind)
                   VALUES (%s, %s, %s, %s) ON CONFLICT (family_id) DO NOTHING""",
                (rec.doc_id, rec.title, rec.publisher or None, doc_kind(rec)),
            )
        conn.execute(
            """INSERT INTO document_version (doc_id, family_id, lang, version_label, access, source_url,
                   local_path, sha256, fetched_at)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
               ON CONFLICT (doc_id) DO UPDATE SET lang = EXCLUDED.lang, version_label = EXCLUDED.version_label,
                   access = EXCLUDED.access, source_url = EXCLUDED.source_url, local_path = EXCLUDED.local_path,
                   sha256 = EXCLUDED.sha256, fetched_at = EXCLUDED.fetched_at""",
            (rec.doc_id, rec.doc_id, rec.lang, rec.version or None, rec.access, rec.url,
             rec.local_path, rec.sha256, _date(rec.downloaded_at)),
        )
        conn.execute("DELETE FROM section WHERE doc_id = %s", (rec.doc_id,))   # chunk、向量跟着级联删除
        scopes = section_campus_scopes(sections)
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
                [(c.chunk_id, c.section_id, c.seq, c.text, c.lang, c.char_count,
                  Jsonb(chunk_scope(scopes.get(c.section_id))),
                  hashlib.sha256(c.text.encode()).hexdigest()) for c in chunks],
            )
