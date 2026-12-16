"""向量检索：pgvector 的余弦距离，HNSW 索引（见 db/init.sql）。"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import uuid

import psycopg

from app.retrieval.embed import Embedder, to_pgvector
from app.retrieval.table_index import build_table_index_texts


def embed_missing(conn: psycopg.Connection, embedder: Embedder, batch: int = 64) -> int:
    """给还没有向量的 chunk 生成向量。重复运行只补新的；换模型时 model 不同，会整批重算。

    表格块（section.kind = 'table'）使用与 BM25、选择性刷新一致的检索表示，不修改 chunk.text 原文。

    SELECT 也要放在 transaction 里：psycopg 默认不自动提交，裸 execute 会隐式开启一个事务，
    后面每批的 conn.transaction() 就变成这个事务里的保存点；调用方直接 close() 时整批向量被回滚
    （入库脚本踩过：提示"已生成 862 个"，库里一个都没有）。
    """
    with conn.transaction():
        rows = conn.execute(
            "SELECT c.chunk_id, c.text, s.kind FROM chunk c "
            "JOIN section s ON s.section_id = c.section_id "
            "LEFT JOIN embedding e ON e.chunk_id = c.chunk_id AND e.model = %s "
            "WHERE e.chunk_id IS NULL ORDER BY c.chunk_id",
            (embedder.name,),
        ).fetchall()
        table_cids = [cid for cid, _, kind in rows if kind == "table"]
        table_texts = (
            build_table_index_texts(conn, include_private=True, chunk_ids=table_cids)
            if table_cids
            else {}
        )
    items = [(cid, table_texts.get(cid, text)) for cid, text, _ in rows]
    for i in range(0, len(items), batch):
        part = items[i:i + batch]
        vecs = embedder.encode([text for _, text in part])
        with conn.transaction(), conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO embedding (chunk_id, model, vector) VALUES (%s, %s, %s::vector)",
                [(cid, embedder.name, to_pgvector(v)) for (cid, _), v in zip(part, vecs)],
            )
    return len(items)


def _backup_digest(payload: dict) -> str:
    canonical = json.dumps(
        {k: v for k, v in payload.items() if k != "sha256"},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _write_backup_json_exclusive(path: Path, payload: dict) -> None:
    """原子写出备份文件且拒绝覆盖已有文件，防止重复执行刷新时丢失原始备份。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"备份文件已存在，拒绝覆盖以保护原始向量：{path}")
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        try:
            os.link(tmp, path)
        except FileExistsError:
            raise FileExistsError(f"备份文件已存在，拒绝覆盖以保护原始向量：{path}") from None
    finally:
        tmp.unlink(missing_ok=True)


def refresh_table_embeddings(
    conn: psycopg.Connection,
    embedder: Embedder,
    *,
    batch: int = 64,
    backup_path: Path | None = None,
    doc_ids: list[str] | None = None,
) -> int:
    """只刷新表格块（section.kind = 'table'）的向量，不改动非表格块向量和 chunk.text 原文。

    原子性与备份保护：
    1. 如指定 backup_path 且文件已存在，立即报错拒绝覆盖，保护原始备份；
    2. 先在内存中分批完成全部表格块编码，任一批次失败都不会修改数据库或创建备份；
    3. 编码全部完成后，在单一事务中快照原向量、独占写出备份并更新全部表格向量。
    """
    if batch <= 0:
        raise ValueError("batch 必须大于 0")
    if backup_path is not None and backup_path.exists():
        raise FileExistsError(f"备份文件已存在，拒绝覆盖以保护原始向量：{backup_path}")

    with conn.transaction():
        table_texts = build_table_index_texts(conn, include_private=True, doc_ids=doc_ids)
    cids = sorted(table_texts)
    if not cids:
        return 0

    encoded: list[tuple[str, str, str]] = []
    for i in range(0, len(cids), batch):
        part_cids = cids[i:i + batch]
        vecs = embedder.encode([table_texts[cid] for cid in part_cids])
        if len(vecs) != len(part_cids):
            raise ValueError(f"向量数量不匹配：输入 {len(part_cids)} 条，返回 {len(vecs)} 条")
        for cid, v in zip(part_cids, vecs):
            encoded.append((cid, embedder.name, to_pgvector(v)))

    wrote_backup = False
    try:
        with conn.transaction():
            if backup_path is not None:
                existing = conn.execute(
                    "SELECT chunk_id, model, vector::text FROM embedding "
                    "WHERE model = %s AND chunk_id = ANY(%s) ORDER BY chunk_id",
                    (embedder.name, cids),
                ).fetchall()
                existing_ids = {cid for cid, _, _ in existing}
                missing_cids = [cid for cid in cids if cid not in existing_ids]
                payload = {
                    "version": 1,
                    "model": embedder.name,
                    "count": len(existing),
                    "table_chunk_ids": cids,
                    "missing_chunk_ids": missing_cids,
                    "embeddings": [
                        {"chunk_id": cid, "model": m, "vector": vec_txt}
                        for cid, m, vec_txt in existing
                    ],
                }
                payload["sha256"] = _backup_digest(payload)
                _write_backup_json_exclusive(backup_path, payload)
                wrote_backup = True
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO embedding (chunk_id, model, vector) VALUES (%s, %s, %s::vector) "
                    "ON CONFLICT (chunk_id, model) DO UPDATE SET vector = EXCLUDED.vector",
                    encoded,
                )
    except BaseException:
        if wrote_backup and backup_path is not None:
            backup_path.unlink(missing_ok=True)
        raise
    return len(cids)


def _validate_vector_text(vec: object, backup_path: Path) -> str:
    if not isinstance(vec, str):
        raise ValueError(f"向量备份格式错误（vector 必须为字符串）：{backup_path}")
    s = vec.strip()
    if not (s.startswith("[") and s.endswith("]")):
        raise ValueError(f"向量备份格式错误（非法 vector 文本）：{backup_path}")
    try:
        vals = json.loads(s)
    except json.JSONDecodeError as exc:
        raise ValueError(f"向量备份格式错误（无法解析 vector）：{backup_path}") from exc
    if not isinstance(vals, list) or not vals or not all(
        isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in vals
    ):
        raise ValueError(f"向量备份格式错误（vector 含非有限数值或为空）：{backup_path}")
    return s


def restore_table_embeddings(conn: psycopg.Connection, backup_path: Path) -> int:
    """从 refresh_table_embeddings 导出的 JSON 备份中恢复原表格向量。

    恢复前严格校验备份完整性与数据库边界：
    - count 必须为整数且与 embeddings 实际条目数一致；
    - table_chunk_ids 必须存在且无重复，embeddings 内每条 chunk_id 必须无重复且落在 table_chunk_ids 内；
    - 存在 missing_chunk_ids / sha256 字段时必须自洽；
    - 所有待写入或待删除的 chunk_id 必须存在于当前库且属于表格节（section.kind = 'table'）。
    """
    data = json.loads(backup_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"无效的向量备份文件：{backup_path}")
    if type(data.get("version")) is not int or data["version"] != 1:
        raise ValueError(f"不支持的向量备份版本：{backup_path}")
    model = data.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ValueError(f"向量备份缺少合法 model：{backup_path}")
    entries = data.get("embeddings")
    if not isinstance(entries, list):
        raise ValueError(f"向量备份缺少 embeddings 列表：{backup_path}")
    count = data.get("count")
    if type(count) is not int or count != len(entries):
        raise ValueError(
            f"向量备份不完整：记录 count={count!r} 与实际 embeddings 数量 {len(entries)} 不一致"
        )
    all_ids = data.get("table_chunk_ids")
    if not isinstance(all_ids, list) or not all(isinstance(cid, str) and cid.strip() for cid in all_ids):
        raise ValueError(f"向量备份缺少合法 table_chunk_ids 列表：{backup_path}")
    all_ids_set = set(all_ids)
    if len(all_ids_set) != len(all_ids):
        raise ValueError(f"向量备份 table_chunk_ids 存在重复项：{backup_path}")

    saved_ids: set[str] = set()
    normalized_entries: list[tuple[str, str, str]] = []
    for e in entries:
        if not isinstance(e, dict):
            raise ValueError(f"向量备份 embeddings 条目格式错误：{backup_path}")
        cid = e.get("chunk_id")
        if not isinstance(cid, str) or not cid.strip():
            raise ValueError(f"向量备份条目缺少 chunk_id：{backup_path}")
        if cid in saved_ids:
            raise ValueError(f"向量备份 embeddings 存在重复 chunk_id（{cid}）：{backup_path}")
        if cid not in all_ids_set:
            raise ValueError(f"向量备份越界：chunk_id {cid} 不在 table_chunk_ids 范围内")
        entry_model = e.get("model", model)
        if not isinstance(entry_model, str) or entry_model != model:
            raise ValueError(f"向量备份条目 model 不一致（{entry_model!r} != {model!r}）：{backup_path}")
        vec_str = _validate_vector_text(e.get("vector"), backup_path)
        saved_ids.add(cid)
        normalized_entries.append((cid, model, vec_str))

    if "missing_chunk_ids" in data:
        missing_ids = data["missing_chunk_ids"]
        if not isinstance(missing_ids, list) or not all(isinstance(cid, str) and cid.strip() for cid in missing_ids):
            raise ValueError(f"向量备份 missing_chunk_ids 格式错误：{backup_path}")
        missing_set = set(missing_ids)
        if (
            len(missing_set) != len(missing_ids)
            or (missing_set & saved_ids)
            or (missing_set | saved_ids) != all_ids_set
        ):
            raise ValueError(f"向量备份 missing_chunk_ids 与 table_chunk_ids/embeddings 不一致：{backup_path}")
        to_delete = list(missing_ids)
    elif saved_ids != all_ids_set:
        raise ValueError(
            f"向量备份不完整：table_chunk_ids 中有 {len(all_ids_set - saved_ids)} 条未出现在 embeddings，"
            f"且缺少 missing_chunk_ids 声明：{backup_path}"
        )
    else:
        to_delete = []

    if "sha256" in data:
        if not isinstance(data["sha256"], str) or data["sha256"] != _backup_digest(data):
            raise ValueError(f"向量备份校验和 sha256 不匹配，文件可能已损坏或被截断：{backup_path}")

    with conn.transaction():
        if all_ids:
            db_rows = conn.execute(
                "SELECT c.chunk_id, s.kind FROM chunk c "
                "JOIN section s ON s.section_id = c.section_id "
                "WHERE c.chunk_id = ANY(%s)",
                (all_ids,),
            ).fetchall()
            db_kinds = dict(db_rows)
            unknown = sorted(all_ids_set - set(db_kinds))
            if unknown:
                raise ValueError(f"向量备份包含当前数据库不存在的 chunk_id：{unknown[:5]}")
            non_table = sorted(cid for cid, kind in db_kinds.items() if kind != "table")
            if non_table:
                raise ValueError(f"向量备份越界：包含非表格块 chunk_id：{non_table[:5]}")

        with conn.cursor() as cur:
            if normalized_entries:
                cur.executemany(
                    "INSERT INTO embedding (chunk_id, model, vector) VALUES (%s, %s, %s::vector) "
                    "ON CONFLICT (chunk_id, model) DO UPDATE SET vector = EXCLUDED.vector",
                    normalized_entries,
                )
            if to_delete:
                cur.execute(
                    "DELETE FROM embedding WHERE model = %s AND chunk_id = ANY(%s)",
                    (model, to_delete),
                )
    return len(normalized_entries)


def vector_search(conn: psycopg.Connection, query_vec: list[float], model: str, k: int,
                  include_private: bool) -> list[tuple[str, float]]:
    """返回 [(chunk_id, 相似度)]，相似度 = 1 - 余弦距离，越大越像。访问控制在 SQL 里做。"""
    access = "" if include_private else " AND v.access = 'public'"
    q = to_pgvector(query_vec)
    rows = conn.execute(
        "SELECT e.chunk_id, 1 - (e.vector <=> %s::vector) AS sim FROM embedding e "
        "JOIN chunk c ON c.chunk_id = e.chunk_id JOIN section s ON s.section_id = c.section_id "
        "JOIN document_version v ON v.doc_id = s.doc_id "
        f"WHERE e.model = %s{access} ORDER BY e.vector <=> %s::vector LIMIT %s",
        (q, model, q, k),
    ).fetchall()
    return [(cid, float(sim)) for cid, sim in rows]


def vector_search_tables(conn: psycopg.Connection, query_vec: list[float], model: str, k: int,
                         include_private: bool) -> list[tuple[str, float]]:
    """只在表格块（section.kind = 'table'）中做精确余弦检索。

    使用 MATERIALIZED CTE 避免 pgvector HNSW 后过滤导致表格块被全局前 ef_search 条非表格块挤掉、
    返回数量不足或漏召回。表格块数量很少（全库几百条），精确扫描只需毫秒级。
    """
    access = "" if include_private else " AND v.access = 'public'"
    q = to_pgvector(query_vec)
    rows = conn.execute(
        "WITH tbl AS MATERIALIZED ("
        "SELECT e.chunk_id, e.vector FROM embedding e "
        "JOIN chunk c ON c.chunk_id = e.chunk_id "
        "JOIN section s ON s.section_id = c.section_id "
        "JOIN document_version v ON v.doc_id = s.doc_id "
        f"WHERE e.model = %s AND s.kind = 'table'{access}"
        ") "
        "SELECT chunk_id, 1 - (vector <=> %s::vector) AS sim "
        "FROM tbl ORDER BY vector <=> %s::vector, chunk_id LIMIT %s",
        (model, q, q, k),
    ).fetchall()
    return [(cid, float(sim)) for cid, sim in rows]
