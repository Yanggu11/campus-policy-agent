"""命令行：解析并切分文档，输出 JSONL 和统计，方便人工检查；加 --db 时同时写进 PostgreSQL。

用法（在仓库根目录）：
    uv run python -m app.ingest --docs-dir /path/to/项目一-文档收集 --preset v0.1 --include-private --db
    uv run python -m app.ingest --docs-dir ... --db --embed      # 同时生成向量（本地模型，见 app/retrieval/embed.py）
    uv run python -m app.ingest --docs-dir ... --docs cl-070,cl-071
    uv run python -m app.ingest --db --refresh-table-embeddings --backup-embeddings out/table-emb-backup.json
    uv run python -m app.ingest --db --restore-embeddings out/table-emb-backup.json

输出写到 out/（已被 git 忽略：里面有非公开文档的原文）。
数据库地址读 .env 里的 DATABASE_URL（本机跑时是 localhost:5433）。
"""
import argparse
import json
import statistics
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from app.config import settings
from app.db import connect
from app.ingest import html_parser, pdf_parser
from app.ingest.chunker import chunk_section
from app.ingest.manifest import load_manifest
from app.ingest.privacy import SKIP_PAGES
from app.ingest.store import write_document
from app.retrieval.embed import get_embedder
from app.retrieval.vector import embed_missing, refresh_table_embeddings, restore_table_embeddings
from app.versions import sync as sync_versions

# v0.1 先做：ECL 学业规章 + 学生站点（ma-vie-etudiante）的中英法页面
PRESETS = {"v0.1": ["cl-112"] + [f"cl-0{n}" for n in range(70, 86)]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs-dir", type=Path, default=settings.docs_dir)
    ap.add_argument("--docs", help="逗号分隔的 doc_id")
    ap.add_argument("--preset", choices=PRESETS)
    ap.add_argument("--include-private", action="store_true", default=settings.include_private,
                    help="加载非公开文档（只在本地用）")
    ap.add_argument("--out", type=Path, default=Path("out/parsed.jsonl"))
    ap.add_argument("--db", action="store_true", help="同时写进数据库（重复写入只重写内容，版本信息之后按 versions.csv 恢复）")
    ap.add_argument("--embed", action="store_true", help="入库后给还没有向量的 chunk 生成向量（需要 --db）")
    ap.add_argument("--refresh-table-embeddings", action="store_true",
                    help="仅按统一表格检索表示刷新表格块向量，不重解析文档（需要 --db；可配合 --docs 和 --backup-embeddings）")
    ap.add_argument("--backup-embeddings", type=Path, default=None,
                    help="与 --refresh-table-embeddings 联用：刷新前把原表格向量备份到指定 JSON 文件")
    ap.add_argument("--restore-embeddings", type=Path, default=None,
                    help="从 --backup-embeddings 生成的 JSON 文件恢复原表格向量（需要 --db）")
    args = ap.parse_args()
    if args.refresh_table_embeddings and args.restore_embeddings is not None:
        ap.error("--refresh-table-embeddings 和 --restore-embeddings 不能同时使用")
    if (args.refresh_table_embeddings or args.restore_embeddings is not None) and not args.db:
        ap.error("--refresh-table-embeddings / --restore-embeddings 需要搭配 --db 使用")
    conn = connect() if args.db else None

    if args.restore_embeddings is not None:
        assert conn is not None
        try:
            n = restore_table_embeddings(conn, args.restore_embeddings)
            print(f"已从 {args.restore_embeddings} 恢复 {n} 个表格块的向量")
        finally:
            conn.close()
        return

    if args.refresh_table_embeddings:
        assert conn is not None
        try:
            doc_ids = sorted(set((args.docs or "").split(",")) - {""}) or None
            n = refresh_table_embeddings(
                conn,
                get_embedder(settings.embedding_model),
                backup_path=args.backup_embeddings,
                doc_ids=doc_ids,
            )
            backup_note = f"（原向量已备份到 {args.backup_embeddings}）" if args.backup_embeddings else ""
            print(f"已刷新 {n} 个表格块的向量（{settings.embedding_model}）{backup_note}")
        finally:
            conn.close()
        return

    records = load_manifest(args.docs_dir, args.include_private)
    wanted = set(PRESETS[args.preset]) if args.preset else set((args.docs or "").split(",")) - {""}
    selected = [r for r in records if not wanted or r.doc_id in wanted]
    missing = wanted - {r.doc_id for r in selected}
    if missing:
        print(f"跳过（不存在、已排除，或是非公开文档但没加 --include-private）：{sorted(missing)}")

    # 网页模板要看整个站点，所以用所有公开网页统计，而不只是选中的几页
    site_pages: dict[str, dict] = {}
    for r in records:
        if r.type == "html":
            site_pages.setdefault(html_parser.site_of(r.url), {})[r.doc_id] = \
                html_parser.page_blocks(r.path.read_text(encoding="utf-8"))
    skip = {site: html_parser.boilerplate(pages) for site, pages in site_pages.items()}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as out:
        for r in selected:
            if r.type == "pdf":
                sections = pdf_parser.parse_pdf(r.doc_id, r.title, r.path, SKIP_PAGES.get(r.doc_id, set()))
            elif r.type == "html":
                sections = html_parser.parse_html(r.doc_id, r.title, r.path, skip[html_parser.site_of(r.url)])
            else:
                print(f"{r.doc_id}: 暂不支持 {r.type}")
                continue
            chunks = [c for s in sections for c in chunk_section(s, r.lang)]
            for s in sections:
                row = asdict(s)
                row.pop("text")
                out.write(json.dumps({"type": "section", **row}, ensure_ascii=False) + "\n")
            for c in chunks:
                out.write(json.dumps({"type": "chunk", **asdict(c)}, ensure_ascii=False) + "\n")
            if conn is not None:
                write_document(conn, r, sections, chunks)
            lens = [c.char_count for c in chunks] or [0]
            kinds = Counter(s.kind for s in sections)
            print(f"{r.doc_id} [{r.access}] {len(sections)} 节 {dict(kinds)} → {len(chunks)} 块，"
                  f"长度中位数 {int(statistics.median(lens))}，最长 {max(lens)}")
    print(f"已写入 {args.out}")
    if conn is not None:
        print("已写入数据库。按 versions.csv 写版本信息：")
        sync_versions(conn, args.docs_dir, args.include_private, write_db=True, quiet=True)
        if args.embed:
            print(f"已生成 {embed_missing(conn, get_embedder(settings.embedding_model))} 个 chunk 的向量（{settings.embedding_model}）")
        conn.close()


if __name__ == "__main__":
    main()
