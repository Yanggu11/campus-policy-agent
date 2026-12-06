"""数据库连接。整个项目只从这里拿连接，方便以后换连接池。"""
import psycopg

from app.config import settings


def connect() -> psycopg.Connection:
    return psycopg.connect(settings.database_url)
