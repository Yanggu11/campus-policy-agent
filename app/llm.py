"""调用大模型（DeepSeek，OpenAI 兼容接口）。查询改写和回答生成共用这一个函数。"""
import json
import time
from contextlib import contextmanager
from contextvars import ContextVar

import httpx

from app.config import settings


class LLMError(Exception):
    """大模型调用失败：网络错误、超时、返回内容不是合法 JSON 等。调用方据此走兜底逻辑。"""


class LLMFormatError(LLMError):
    """接口调用成功，但模型输出的格式不对：坏 JSON、不是对象、输出被截断。

    只有这一类值得原样重试（Verifier 设计 V0）；超时和 HTTP 错误重试只会让 P95 翻倍。
    truncated=True 表示是 max_tokens 不够，重试时要加大额度。
    """

    def __init__(self, msg: str, truncated: bool = False):
        super().__init__(msg)
        self.truncated = truncated


def first_json(content: str):
    """解析第一个 JSON 值。模型偶尔在一个对象后面再写一个（12-10 dev-025："Extra data"），后面的不要。"""
    data, _ = json.JSONDecoder().raw_decode(content.strip())
    return data


_calls = 0
_collectors: ContextVar[tuple] = ContextVar("llm_collectors", default=())


@contextmanager
def collect():
    """收集这段代码里每次大模型调用的 token 用量和耗时：with collect() as calls: ...

    可以嵌套（外层也会收到）；用 ContextVar，接口并发时各请求互不干扰。
    每条：prompt / completion / reasoning / cache_hit（token 数）、seconds、error（失败时）。"""
    rec: list[dict] = []
    tok = _collectors.set(_collectors.get() + (rec,))
    try:
        yield rec
    finally:
        _collectors.reset(tok)


def _record(entry: dict) -> None:
    for rec in _collectors.get():
        rec.append(entry)


def usage_entry(body: dict, seconds: float) -> dict:
    u = body.get("usage") or {}
    return {"prompt": u.get("prompt_tokens"), "completion": u.get("completion_tokens"),
            "reasoning": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
            "cache_hit": u.get("prompt_cache_hit_tokens"), "seconds": round(seconds, 2)}


def call_count() -> int:
    """进程里一共调了几次大模型（含失败的）。评测用来算每题平均调用次数。"""
    return _calls


def chat_json(prompt: str, *, system: str | None = None, max_tokens: int = 400, timeout: float = 8.0,
              temperature: float = 0.0) -> dict:
    """发一轮对话，要求返回 JSON 对象。

    max_tokens 不能太小：deepseek-v4-flash 会先占用一部分 token 做推理，太小时 content 是空的（踩过的坑）。
    格式错误抛 LLMFormatError，其余失败抛 LLMError。
    """
    global _calls
    _calls += 1
    t0 = time.perf_counter()
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    try:
        resp = httpx.post(
            f"{settings.deepseek_base_url}/chat/completions",
            headers={"Authorization": f"Bearer {settings.deepseek_api_key}"},
            json={"model": settings.deepseek_model, "messages": messages,
                  "response_format": {"type": "json_object"},
                  "max_tokens": max_tokens, "temperature": temperature},
            timeout=timeout,
        )
        resp.raise_for_status()
        body = resp.json()
        choice = body["choices"][0]
        content = choice["message"]["content"]
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as e:
        _record({"seconds": round(time.perf_counter() - t0, 2), "error": type(e).__name__})
        raise LLMError(f"{type(e).__name__}: {e}") from e
    entry = usage_entry(body, time.perf_counter() - t0)
    _record(entry)
    if choice.get("finish_reason") == "length":
        entry["error"] = "truncated"
        # 推理 token 也算在 max_tokens 里：推理用完额度时正文为空或写到一半，报清楚原因
        raise LLMFormatError(f"输出被截断（max_tokens={max_tokens} 不够，推理占掉了大部分）", truncated=True)
    try:
        data = first_json(content)
    except (ValueError, AttributeError) as e:          # 坏 JSON；content 为 None 时 .strip() 报 AttributeError
        entry["error"] = "bad_json"
        raise LLMFormatError(f"{type(e).__name__}: {e}") from e
    if not isinstance(data, dict):
        raise LLMFormatError("返回的 JSON 不是对象")
    return data
