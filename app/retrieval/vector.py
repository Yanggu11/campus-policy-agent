"""向量检索：pgvector 的余弦距离，HNSW 索引（见 db/init.sql）。"""
import psycopg

from app.retrieval.embed import Embedder, to_pgvector


def embed_missing(conn: psycopg.Connection, embedder: Embedder, batch: int = 64) -> int:
    """给还没有向量的 chunk 生成向量。重复运行只补新的；换模型时 model 不同，会整批重算。

    SELECT 也要放在 transaction 里：psycopg 默认不自动提交，裸 execute 会隐式开启一个事务，
    后面每批的 conn.transaction() 就变成这个事务里的保存点；调用方直接 close() 时整批向量被回滚
    （入库脚本踩过：提示"已生成 862 个"，库里一个都没有）。
    """
    with conn.transaction():
        rows = conn.execute(
            "SELECT c.chunk_id, c.text FROM chunk c LEFT JOIN embedding e "
            "ON e.chunk_id = c.chunk_id AND e.model = %s WHERE e.chunk_id IS NULL ORDER BY c.chunk_id",
            (embedder.name,),
        ).fetchall()
    for i in range(0, len(rows), batch):
        part = rows[i:i + batch]
        vecs = embedder.encode([text for _, text in part])
        with conn.transaction(), conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO embedding (chunk_id, model, vector) VALUES (%s, %s, %s::vector)",
                [(cid, embedder.name, to_pgvector(v)) for (cid, _), v in zip(part, vecs)],
            )
    return len(rows)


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
