"""所有测试都按代码里的默认模型配置跑，不受 .env 里 LLM_PRESET 等设置的影响。"""
import pytest

from app.config import settings
from app.llm import ROLES


@pytest.fixture(autouse=True)
def default_llm_config(monkeypatch):
    monkeypatch.setattr(settings, "llm_preset", "formal")
    monkeypatch.setattr(settings, "deepseek_model", "deepseek-flash")
    monkeypatch.setattr(settings, "qwen_model", "qwen3.7-flash")
    monkeypatch.setattr(settings, "deepseek_base_url", "https://api.deepseek.com")
    monkeypatch.setattr(settings, "qwen_base_url", "https://maas.qianwenaiapi.com/compatible-mode/v1")
    for r in ROLES:
        monkeypatch.setattr(settings, f"{r}_provider", "")
        monkeypatch.setattr(settings, f"{r}_model", "")
        monkeypatch.setattr(settings, f"{r}_thinking", "")
