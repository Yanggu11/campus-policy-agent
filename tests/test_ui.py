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


def test_page_supports_trilingual_ui_and_as_of_date():
    src = INDEX_HTML.read_text(encoding="utf-8")
    for lang_btn in ('data-lang="zh"', 'data-lang="en"', 'data-lang="fr"'):
        assert lang_btn in src
    assert 'id="as-of"' in src and 'params.set("as_of", asOf)' in src


def test_page_renders_real_verify_trace_and_version_lookup():
    src = INDEX_HTML.read_text(encoding="utf-8")
    # 核查轨迹只依据后端返回的 verify 字段，不伪造流式步骤
    for field in ("retrieval_retry", "retry_added", "sufficiency_after", "issues_first", "issues_left", "rewritten"):
        assert field in src
    # 支持从公开出处调用 /versions 查同族版本，并区分日期未知、历史版本与资料不足
    assert '"/versions?"' in src
    for st in ("current", "parallel", "superseded", "older_edition", "other_year", "unknown", "archived"):
        assert f"{st}:" in src


def test_page_handles_cancel_retry_and_safe_urls():
    src = INDEX_HTML.read_text(encoding="utf-8")
    assert "AbortController" in src
    assert "retry-btn" in src
    assert 'x.protocol === "http:" || x.protocol === "https:"' in src
    assert 'rel = "noopener noreferrer"' in src


def test_page_supports_sse_progress_fallback_and_agent_trace():
    src = INDEX_HTML.read_text(encoding="utf-8")
    # 消费真实后端 SSE 进度流，并保留 /ask 同步回退与重复请求防抖
    assert '"/ask/stream?"' in src
    assert '"/ask?"' in src
    assert 'id="live-steps"' in src
    assert 'id="engine-select"' in src
    assert "state.inFlight" in src
    # 可展开执行轨迹支持工具调用、停止原因与并行批次提示，且不展示原始思维链
    for key in ("tool_calls", "stop_reason", "needs_clarification", "trace-meta"):
        assert key in src
    assert "reasoning_content" not in src


def test_page_supports_multiturn_chat_clarify_isolation_and_safe_token_transport():
    src = INDEX_HTML.read_text(encoding="utf-8")
    # 保留单轮面板并新增多轮会话模式、新建/清空会话
    for marker in (
        'id="mode-switch"',
        'id="single-panel"',
        'id="chat-panel"',
        'id="chat-new-btn"',
        'id="chat-clear-btn"',
        'id="chat-slots-bar"',
        'id="chat-thread"',
        'id="chat-form"',
    ):
        assert marker in src
    # 多轮接口走 POST /chat 与 DELETE /chat（X-Chat-Session 头），显式开启主动追问，打字与按钮均带 pending_id
    assert 'fetch("/chat"' in src
    assert '"X-Chat-Session"' in src
    assert "enable_clarify: true" in src
    assert "payload.pending_id = c.pending.pending_id" in src
    assert "clarify_choice: choiceValue" in src
    # 展示“理解为”、条件与纠正、暂停/恢复状态以及按轮隔离的引用出处
    for marker in (
        "chatUnderstoodLabel",
        "chatCorrectionTag",
        "chatPendingPill",
        "chatResumedPill",
        "chat-src-",
        "chat-sources-",
    ):
        assert marker in src
    # 会话令牌绝不进入 URL 查询参数
    assert 'params.set("session_id"' not in src
    assert "session_id=" not in src


def test_page_clears_expired_session_and_pending_on_session_not_found():
    import re
    from app.agent.chat import SessionStore, InvalidResumeError

    src = INDEX_HTML.read_text(encoding="utf-8")
    # 后端 session_not_found 的真实错误文案必须能被前端 409 清理分支命中
    store = SessionStore()
    try:
        store.acquire_existing("pub", "expired-session-token")
    except InvalidResumeError as exc:
        backend_msg = exc.message
    else:
        raise AssertionError("acquire_existing 应抛出 session_not_found")

    m = re.search(r"resp\.status === 409 && /([^/]+)/\.test\(detailStr\)", src)
    assert m is not None, "前端缺少 409 session_not_found 清理分支"
    assert re.search(m.group(1), backend_msg), f"前端正则 /{m.group(1)}/ 未匹配后端消息：{backend_msg!r}"
    # 命中会话过期后必须取消旧追问卡片、清空 pending、sessionId 与 slots，避免保留过期按钮
    block = src[m.start():m.start() + 500]
    assert 'oldItem.clarifyState = "cancelled"' in block
    assert "c.pending = null" in block
    assert "c.sessionId = null" in block
    assert "c.slots = {}" in block
