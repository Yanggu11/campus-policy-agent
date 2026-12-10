"""问答网页：首页能打开，页面里没有把文档内容当 HTML 插入的写法。"""
from fastapi.testclient import TestClient

from app.main import INDEX_HTML, app

client = TestClient(app)


def test_home_serves_the_page():
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/html")
    assert 'id="ask-form"' in resp.text and "/ask?" in resp.text


def test_page_never_injects_html():
    # 原文来自网页和 PDF，不可信：页面只用 textContent 写入，不用 innerHTML / insertAdjacentHTML
    src = INDEX_HTML.read_text(encoding="utf-8")
    assert "innerHTML" not in src and "insertAdjacentHTML" not in src and "document.write" not in src


def test_page_warns_when_private_docs_loaded():
    # 加载了非公开文档时页面要有醒目提示，防止截图、演示时泄露
    src = INDEX_HTML.read_text(encoding="utf-8")
    assert 'id="private-banner"' in src and "include_private" in src
