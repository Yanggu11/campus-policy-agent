"""所有测试都按代码里的默认模型配置跑，不受 .env 里 LLM_PRESET 等设置的影响。"""
import httpx
import pytest

from app.config import settings
from app.llm import ROLES


@pytest.fixture(autouse=True)
def default_llm_config(monkeypatch):
    monkeypatch.setattr(settings, "feedback_public_url", "")
    monkeypatch.setattr(settings, "feedback_private_url", "")
    monkeypatch.setattr(settings, "deepseek_api_key", "")
    monkeypatch.setattr(settings, "qwen_api_key", "")
    monkeypatch.setattr(settings, "llm_preset", "formal")
    monkeypatch.setattr(settings, "deepseek_model", "deepseek-flash")
    monkeypatch.setattr(settings, "qwen_model", "qwen3.7-flash")
    monkeypatch.setattr(settings, "deepseek_base_url", "https://api.deepseek.com")
    monkeypatch.setattr(settings, "qwen_base_url", "https://maas.qianwenaiapi.com/compatible-mode/v1")
    for r in ROLES:
        monkeypatch.setattr(settings, f"{r}_provider", "")
        monkeypatch.setattr(settings, f"{r}_model", "")
        monkeypatch.setattr(settings, f"{r}_thinking", "")


@pytest.fixture(autouse=True)
def block_external_http(monkeypatch):
    """阻断真实 HTTP 传输，保留测试客户端与模拟响应。即使业务捕获异常也要让测试失败。"""
    attempts = []

    def block(transport, request):
        attempts.append(request.url.host)
        raise AssertionError("测试触发了真实 HTTP 请求")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", block)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", block)
    yield
    assert not attempts, f"测试尝试外发 {len(attempts)} 次，目标主机 {set(attempts)}"
