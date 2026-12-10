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
