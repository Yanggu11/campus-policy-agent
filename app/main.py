"""FastAPI 入口。v0.1 骨架只有健康检查，后面在这里挂检索和问答接口。"""
import psycopg
from fastapi import FastAPI

from app.config import settings

app = FastAPI(title="Campus Policy Agent", version="0.0.1")


def check_db() -> str:
    """连得上数据库、而且 pgvector 扩展已经装好，才算 ok。"""
    try:
        with psycopg.connect(settings.database_url, connect_timeout=2) as conn:
            row = conn.execute(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            ).fetchone()
        return "ok" if row else "no-pgvector"
    except psycopg.OperationalError:
        return "down"


@app.get("/health")
def health() -> dict:
    # 数据库挂了也返回 200：接口本身活着，具体哪里坏了看字段，方便排查
    return {
        "status": "ok",
        "db": check_db(),
        "docs_dir_exists": settings.docs_dir.is_dir(),
        "include_private": settings.include_private,
    }
