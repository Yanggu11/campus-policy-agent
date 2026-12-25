"""分环节的模型配置、供应商白名单、思考开关、用量字段、调用缓存、费用计算。不真的调网络。"""
import json
from datetime import datetime, timezone

import httpx
import pytest

from app import llm
from app.config import settings
from evals import cost, runopts


def capture_post(content='{"ok": 1}', usage=None, model="m-served"):
    def post(url, **kw):
        post.calls.append((url, kw))
        return httpx.Response(200, json={"model": model, "usage": usage or {},
                                         "choices": [{"finish_reason": "stop", "message": {"content": content}}]},
                              request=httpx.Request("POST", url))
    post.calls = []
    return post


def test_default_is_deepseek_flash_for_all_roles():
    for r in llm.ROLES:
        c = llm.role_config(r)
        assert (c.provider, c.model, c.thinking) == ("deepseek", "deepseek-flash", "default")
    assert llm.role_config("judge").timeout == settings.judge_timeout


def test_dev_preset_and_per_role_override(monkeypatch):
    monkeypatch.setattr(settings, "llm_preset", "dev")
    monkeypatch.setattr(settings, "judge_provider", "deepseek")
    assert llm.role_config("rewrite").thinking == "off"          # dev 的改写默认关思考
    assert llm.role_config("answer").thinking == "off"
    assert llm.role_config("judge").thinking == "default"
    monkeypatch.setattr(settings, "rewrite_thinking", "on")
    assert llm.role_config("rewrite").thinking == "on"
    monkeypatch.setattr(settings, "rewrite_thinking", "off")
    assert llm.role_config("answer").provider == "qwen"
    assert llm.role_config("answer").model == "qwen3.7-flash"
    assert llm.role_config("judge").provider == "deepseek"
    assert llm.role_config("rewrite").thinking == "off"


def test_unknown_provider_or_host_is_refused_before_sending(monkeypatch):
    post = capture_post()
    monkeypatch.setattr(llm.httpx, "post", post)
    monkeypatch.setattr(settings, "answer_provider", "openai")
    with pytest.raises(llm.LLMConfigError, match="白名单"):
        llm.chat_json("q", role="answer")
    monkeypatch.setattr(settings, "answer_provider", "")
    monkeypatch.setattr(settings, "deepseek_base_url", "https://evil.example.com")
    with pytest.raises(llm.LLMConfigError, match="白名单"):
        llm.chat_json("q", role="answer")
    monkeypatch.setattr(settings, "deepseek_base_url", "http://api.deepseek.com")      # 不是 https 也不行
    with pytest.raises(llm.LLMConfigError):
        llm.chat_json("q", role="answer")
    assert post.calls == []
    assert not llm.has_key("answer")


def test_bad_preset_is_refused(monkeypatch):
    monkeypatch.setattr(settings, "llm_preset", "cheap")
    with pytest.raises(llm.LLMConfigError):
        llm.role_config("rewrite")


def test_private_content_allowed_for_both_whitelisted_providers(monkeypatch):
    monkeypatch.setattr(llm.httpx, "post", capture_post())
    for preset in ("formal", "dev"):
        monkeypatch.setattr(settings, "llm_preset", preset)
        assert llm.chat_json("q", role="answer", private=True) == {"ok": 1}
    monkeypatch.setattr(settings, "include_private", True)
    llm.check_llm_config()


def test_provider_without_private_permission_is_blocked(monkeypatch):
    post = capture_post()
    monkeypatch.setattr(llm.httpx, "post", post)
    monkeypatch.setitem(llm.PROVIDERS, "qwen", llm.PROVIDERS["qwen"] | {"private_ok": False})
    monkeypatch.setattr(settings, "llm_preset", "dev")
    with pytest.raises(llm.LLMConfigError, match="非公开"):
        llm.chat_json("q", role="judge", private=True)
    assert llm.chat_json("q", role="judge", private=False) == {"ok": 1}
    monkeypatch.setattr(settings, "include_private", True)
    with pytest.raises(llm.LLMConfigError):
        llm.check_llm_config()


def test_request_uses_role_endpoint_model_and_thinking_param(monkeypatch):
    post = capture_post()
    monkeypatch.setattr(llm.httpx, "post", post)
    monkeypatch.setattr(settings, "rewrite_provider", "qwen")
    monkeypatch.setattr(settings, "rewrite_thinking", "off")
    monkeypatch.setattr(settings, "answer_thinking", "off")
    llm.chat_json("q", role="rewrite")
    llm.chat_json("q", role="answer")
    llm.chat_json("q", role="judge")
    (u1, k1), (u2, k2), (u3, k3) = post.calls
    assert u1.startswith("https://maas.qianwenaiapi.com/") and k1["json"]["model"] == "qwen3.7-flash"
    assert k1["json"]["enable_thinking"] is False and "thinking" not in k1["json"]
    assert u2.startswith("https://api.deepseek.com/") and k2["json"]["thinking"] == {"type": "disabled"}
    assert "thinking" not in k3["json"] and "enable_thinking" not in k3["json"]       # default：不传参数
    assert k3["timeout"] == settings.judge_timeout


def test_usage_fields_of_both_providers(monkeypatch):
    ds = {"prompt_tokens": 100, "completion_tokens": 50, "prompt_cache_hit_tokens": 60,
          "completion_tokens_details": {"reasoning_tokens": 30}}
    qw = {"prompt_tokens": 100, "completion_tokens": 50, "prompt_tokens_details": {"cached_tokens": 40}}
    assert llm.usage_entry({"usage": ds, "model": "x"}, 1.0)["cache_hit"] == 60
    e = llm.usage_entry({"usage": qw}, 1.0)
    assert (e["cache_hit"], e["reasoning"]) == (40, None)
    monkeypatch.setattr(llm.httpx, "post", capture_post(usage=ds, model="DeepSeek-V4.1-Flash"))
    with llm.collect() as calls:
        llm.chat_json("q", role="judge")
    assert calls[0]["role"] == "judge" and calls[0]["model"] == "DeepSeek-V4.1-Flash"
    assert calls[0]["request_model"] == "deepseek-flash" and "peak" in calls[0]


def test_peak_hours():
    # 北京时间周三 10:00 = UTC 02:00；周三 13:00 午休；周六 10:00
    assert llm.is_peak("deepseek", datetime(2026, 12, 16, 2, tzinfo=timezone.utc))
    assert not llm.is_peak("deepseek", datetime(2026, 12, 16, 5, tzinfo=timezone.utc))
    assert not llm.is_peak("deepseek", datetime(2026, 12, 19, 2, tzinfo=timezone.utc))
    assert not llm.is_peak("qwen", datetime(2026, 12, 16, 2, tzinfo=timezone.utc))


def test_call_cache_hits_only_identical_requests(monkeypatch, tmp_path):
    post = capture_post(usage={"prompt_tokens": 10, "completion_tokens": 5})
    monkeypatch.setattr(llm.httpx, "post", post)
    with llm.use_cache(tmp_path, {"judge"}):
        llm.chat_json("q", role="judge", system="s")
        with llm.collect() as calls:
            assert llm.chat_json("q", role="judge", system="s") == {"ok": 1}
        assert calls[0]["cached"] and calls[0]["prompt"] == 10
        llm.chat_json("q2", role="judge", system="s")            # 提示词不同
        llm.chat_json("q", role="judge", system="s2")            # 系统提示不同
        llm.chat_json("q", role="judge", system="s", max_tokens=999)
        monkeypatch.setattr(settings, "judge_thinking", "off")   # 思考模式不同
        llm.chat_json("q", role="judge", system="s")
        monkeypatch.setattr(settings, "judge_thinking", "")
        monkeypatch.setattr(settings, "judge_provider", "qwen")  # 模型不同
        llm.chat_json("q", role="judge", system="s")
        monkeypatch.setattr(settings, "judge_provider", "")
        llm.chat_json("q", role="answer", system="s")            # 没开缓存的环节
        llm.chat_json("q", role="answer", system="s")
    assert len(post.calls) == 8
    with llm.use_cache(tmp_path, {"judge"}) as c:                # 重新打开：从文件读回
        llm.chat_json("q", role="judge", system="s")
        assert c.hits["judge"] == 1
    assert len(post.calls) == 8
    assert "Bearer" not in (tmp_path / "judge.jsonl").read_text(encoding="utf-8")


def test_failed_calls_are_not_cached(monkeypatch, tmp_path):
    monkeypatch.setattr(llm.httpx, "post", capture_post(content="not json"))
    with llm.use_cache(tmp_path, {"answer"}):
        with pytest.raises(llm.LLMFormatError):
            llm.chat_json("q", role="answer")
    assert not (tmp_path / "answer.jsonl").exists()


def test_cost_tiers_peak_and_cached():
    base = {"prompt": 1_000_000, "cache_hit": 0, "completion": 1_000_000}
    assert cost.entry_cost(base | {"provider": "deepseek", "request_model": "deepseek-flash", "peak": False}) == 5.0
    assert cost.entry_cost(base | {"provider": "deepseek", "request_model": "deepseek-flash", "peak": True}) == 10.0
    assert cost.entry_cost(base | {"provider": "deepseek", "request_model": "deepseek-v4-flash"}) == 5.0
    small = {"provider": "qwen", "request_model": "qwen3.7-flash", "prompt": 10_000, "cache_hit": 5_000, "completion": 1_000}
    assert cost.entry_cost(small) == pytest.approx((5000 * 0.04 + 5000 * 0.2 + 1000 * 0.8) / 1e6)
    big = small | {"prompt": 100_000, "cache_hit": 0}
    assert cost.entry_cost(big) == pytest.approx((100_000 * 0.6 + 1000 * 2.4) / 1e6)
    assert cost.entry_cost(small | {"cached": True}) == 0.0
    old = {"prompt": 1000, "completion": 1000}                     # 12-13 以前的记录：按 DeepSeek 算
    assert cost.entry_cost(old) == pytest.approx((1000 * 1 + 1000 * 4) / 1e6)


def test_cost_report_by_role():
    es = [{"role": "answer", "provider": "qwen", "request_model": "qwen3.7-flash", "prompt": 1000, "completion": 100},
          {"role": "judge", "provider": "qwen", "request_model": "qwen3.7-flash", "prompt": 1000, "completion": 100,
           "cached": True},
          {"role": "rewrite", "provider": "qwen", "request_model": "qwen3.7-flash", "error": "ReadTimeout"}]
    rep = cost.report(es)
    assert rep["answer"]["calls"] == 1 and rep["judge"]["cached"] == 1 and rep["judge"]["cost"] == 0
    assert rep["judge"]["saved"] > 0 and rep["rewrite"]["failed"] == 1
    assert rep["total"]["cost"] == rep["answer"]["cost"]


def test_estimate_uses_role_provider(monkeypatch):
    monkeypatch.setattr(settings, "llm_preset", "dev")
    dev = cost.estimate({"answer": 15, "judge": 15})
    monkeypatch.setattr(settings, "llm_preset", "formal")
    formal = cost.estimate({"answer": 15, "judge": 15})
    assert 0 < dev["total"] < formal["total"]
    assert "rewrite" not in cost.estimate({"rewrite": 0, "answer": 15})
    assert cost.estimate({"rewrite": 3})["rewrite"]["calls"] == 3              # 改写按真正会调用的题数估


def test_pricing_has_sources():
    for p in ("deepseek", "qwen"):
        assert cost.PRICING[p]["source"].startswith("https://")


class Args:
    def __init__(self, **kw):
        self.__dict__ |= {"no_cache": False, "gen_cache": False, "timing": False, "tag": ""} | kw


def test_cache_roles(monkeypatch):
    monkeypatch.setattr(settings, "llm_preset", "dev")
    assert runopts.cache_roles(Args()) == {"rewrite", "answer", "judge"}
    assert runopts.cache_roles(Args(timing=True)) == {"judge"}          # 正式测延迟：不复用生成
    assert runopts.cache_roles(Args(tag="run2")) == {"judge"}           # 稳定性实验：不复用生成
    assert runopts.cache_roles(Args(no_cache=True)) == set()
    monkeypatch.setattr(settings, "llm_preset", "formal")
    assert runopts.cache_roles(Args()) == {"judge"}
    assert runopts.cache_roles(Args(gen_cache=True)) == {"rewrite", "answer", "judge"}


def test_quick_set_ids_exist():
    from evals.common import load
    ids = runopts.quick_ids("dev", private=False)
    known = {i["id"] for i in load("dev")}
    assert ids <= known and 10 <= len(ids) <= 15


def test_estimate_prices_each_call_not_the_sum(monkeypatch):
    """千问按单次请求的输入长度分档：100 次调用的输入加起来超过 32K，也还是第一档的价格。"""
    monkeypatch.setattr(settings, "llm_preset", "dev")
    one = cost.estimate({"judge": 1})["judge"]["cost"]
    assert cost.estimate({"judge": 100})["judge"]["cost"] == pytest.approx(one * 100, rel=0.03)


def test_cost_report_distinguishes_zero_cached_known_and_unknown_usage_and_estimate_wording(monkeypatch):
    """T16 二轮第三步：
    1) ReadTimeout 无用量不得报告为完整合计 0.0000 元，必须单列未知用量请求数与总费用不完整；
    2) 区分真实零用量、本地缓存命中、已知用量（含带用量的截断/格式错误/重试）与未知用量；
    3) 历史平均用量预计费用不得标为费用上限。"""
    # 1) 仅有一次 ReadTimeout 无用量
    timeout_only = cost.report([
        {"role": "answer", "provider": "qwen", "request_model": "qwen3.7-flash", "error": "ReadTimeout"},
    ])
    assert timeout_only["answer"]["calls"] == 1
    assert timeout_only["answer"]["unknown_usage_calls"] == 1
    assert timeout_only["answer"]["known_usage_calls"] == 0
    assert timeout_only["answer"]["cost_complete"] is False
    assert timeout_only["total"]["unknown_usage_calls"] == 1
    assert timeout_only["total"]["cost_complete"] is False
    txt_timeout = cost.format_report(timeout_only)
    assert "合计 0.0000 元" not in txt_timeout
    assert "已知费用小计 0.0000 元" in txt_timeout
    assert "总费用不完整：另有 1 次真实请求用量未知" in txt_timeout

    # 2) 混合：截断但有返回用量 + 格式错但有返回用量 + 真实零用量 + 本地缓存命中 + 未知用量超时
    mixed = cost.report([
        {"role": "answer", "provider": "deepseek", "request_model": "deepseek-flash",
         "prompt": 1000, "completion": 500, "error": "truncated"},
        {"role": "answer", "provider": "deepseek", "request_model": "deepseek-flash",
         "prompt": 1000, "completion": 400, "error": "invalid"},
        {"role": "answer", "provider": "deepseek", "request_model": "deepseek-flash",
         "prompt": 0, "completion": 0},
        {"role": "judge", "provider": "deepseek", "request_model": "deepseek-flash",
         "prompt": 1000, "completion": 200, "cached": True},
        {"role": "rewrite", "provider": "deepseek", "request_model": "deepseek-flash",
         "error": "ReadTimeout"},
    ])
    assert mixed["answer"]["calls"] == 3 and mixed["answer"]["known_usage_calls"] == 3
    assert mixed["answer"]["zero_usage_calls"] == 1 and mixed["answer"]["unknown_usage_calls"] == 0
    assert mixed["answer"]["cost_complete"] is True and mixed["answer"]["known_cost"] > 0
    assert mixed["judge"]["calls"] == 0 and mixed["judge"]["cached"] == 1 and mixed["judge"]["saved"] > 0
    assert mixed["judge"]["unknown_usage_calls"] == 0 and mixed["judge"]["cost_complete"] is True
    assert mixed["rewrite"]["calls"] == 1 and mixed["rewrite"]["unknown_usage_calls"] == 1
    assert mixed["rewrite"]["cost_complete"] is False
    assert mixed["total"]["calls"] == 4 and mixed["total"]["cached"] == 1
    assert mixed["total"]["known_usage_calls"] == 3 and mixed["total"]["zero_usage_calls"] == 1
    assert mixed["total"]["unknown_usage_calls"] == 1 and mixed["total"]["cost_complete"] is False
    txt_mixed = cost.format_report(mixed)
    assert "真实零用量 1 次" in txt_mixed and "用量未知 1 次" in txt_mixed and "已知费用小计" in txt_mixed

    # 3) 仅有真实零用量（无未知用量）：费用完整，标明真实零用量
    zero_only = cost.report([
        {"role": "answer", "provider": "qwen", "request_model": "qwen3.7-flash", "prompt": 0, "completion": 0},
    ])
    assert zero_only["total"]["cost_complete"] is True and zero_only["total"]["zero_usage_calls"] == 1
    assert zero_only["total"]["unknown_usage_calls"] == 0
    assert "合计 0.0000 元（含真实零用量 1 次）" in cost.format_report(zero_only)

    # 4) 历史均值预估费用不得标为上限
    monkeypatch.setattr(settings, "llm_preset", "formal")
    est_txt = cost.format_estimate(cost.estimate({"answer": 5, "judge": 5}))
    assert "非费用上限" in est_txt and "预计费用（上限" not in est_txt
