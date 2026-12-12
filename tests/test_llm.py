"""chat_json 的错误处理：不真的调网络。"""
import httpx
import pytest

from app import llm


def fake_post(content, finish="stop"):
    def post(url, **kw):
        return httpx.Response(200, json={"choices": [{"finish_reason": finish, "message": {"content": content}}]},
                              request=httpx.Request("POST", url))
    return post


def test_truncated_output_reports_max_tokens(monkeypatch):
    # 推理用完 max_tokens 时正文为空，要报"被截断"而不是含糊的 JSON 解析错误
    monkeypatch.setattr(llm.httpx, "post", fake_post("", finish="length"))
    with pytest.raises(llm.LLMError, match="截断"):
        llm.chat_json("q", max_tokens=100)


def test_valid_json_object(monkeypatch):
    monkeypatch.setattr(llm.httpx, "post", fake_post('{"a": 1}'))
    assert llm.chat_json("q") == {"a": 1}


def test_extra_json_after_first_object_ignored(monkeypatch):
    # 模型偶尔输出两个 JSON 对象，取第一个，不当成失败
    monkeypatch.setattr(llm.httpx, "post", fake_post('{"found": false, "answer": "x"}\n\n{"found": false}'))
    assert llm.chat_json("q") == {"found": False, "answer": "x"}


def test_not_json_still_an_error(monkeypatch):
    monkeypatch.setattr(llm.httpx, "post", fake_post("not json"))
    with pytest.raises(llm.LLMError):
        llm.chat_json("q")


def test_format_errors_are_a_subclass(monkeypatch):
    # 坏 JSON、截断、不是对象都算格式错误（可重试）；HTTP 错误不算
    for content, finish in [("not json", "stop"), ("", "length"), ("[1, 2]", "stop"), (None, "stop")]:
        monkeypatch.setattr(llm.httpx, "post", fake_post(content, finish))
        with pytest.raises(llm.LLMFormatError) as e:
            llm.chat_json("q")
        assert e.value.truncated == (finish == "length")

    def http_500(url, **kw):
        return httpx.Response(500, request=httpx.Request("POST", url))
    monkeypatch.setattr(llm.httpx, "post", http_500)
    with pytest.raises(llm.LLMError) as e:
        llm.chat_json("q")
    assert not isinstance(e.value, llm.LLMFormatError)


def test_temperature_passed_through(monkeypatch):
    seen = {}

    def post(url, **kw):
        seen.update(kw["json"])
        return fake_post('{"a": 1}')(url, **kw)
    monkeypatch.setattr(llm.httpx, "post", post)
    llm.chat_json("q", temperature=0.2)
    assert seen["temperature"] == 0.2


def test_call_count_increments_even_on_failure(monkeypatch):
    import httpx
    from app import llm
    def boom(*a, **k):
        raise httpx.ConnectError("x")
    monkeypatch.setattr(llm.httpx, "post", boom)
    n = llm.call_count()
    try:
        llm.chat_json("p")
    except llm.LLMError:
        pass
    assert llm.call_count() == n + 1


def test_collect_records_usage_nested(monkeypatch):
    from app import llm

    class R:
        def raise_for_status(self): pass
        def json(self):
            return {"choices": [{"message": {"content": '{"a": 1}'}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 40,
                              "completion_tokens_details": {"reasoning_tokens": 30}, "prompt_cache_hit_tokens": 64}}
    monkeypatch.setattr(llm.httpx, "post", lambda *a, **k: R())
    with llm.collect() as outer:
        with llm.collect() as inner:
            llm.chat_json("p")
        llm.chat_json("p")
    assert len(inner) == 1 and len(outer) == 2
    assert {k: inner[0][k] for k in ("prompt", "completion", "reasoning", "cache_hit")} == \
        {"prompt": 100, "completion": 40, "reasoning": 30, "cache_hit": 64}
