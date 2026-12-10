from fastapi.testclient import TestClient

from app import main
from app.config import Settings
from app.main import app

client = TestClient(app)


def test_health_when_db_down(monkeypatch):
    monkeypatch.setattr(main, "check_db", lambda: "down")
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["db"] == "down"


def test_private_docs_off_by_default(monkeypatch):
    # 不读 .env、不读环境变量时，默认不加载非公开文档：忘了配置也不会意外暴露内网内容
    monkeypatch.delenv("INCLUDE_PRIVATE", raising=False)
    assert Settings(_env_file=None).include_private is False


def test_warm_up_failure_does_not_crash(monkeypatch):
    # 预热只是优化：数据库没起来、模型加载失败都只打印一行，服务照常启动
    def boom():
        raise RuntimeError("db not ready")
    monkeypatch.setattr(main, "embedder", boom)
    main.warm_up()
