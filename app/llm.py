"""调用大模型（DeepSeek，OpenAI 兼容接口）。查询改写和回答生成共用这一个函数。"""
import json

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


def chat_json(prompt: str, *, system: str | None = None, max_tokens: int = 400, timeout: float = 8.0,
              temperature: float = 0.0) -> dict:
    """发一轮对话，要求返回 JSON 对象。

    max_tokens 不能太小：deepseek-v4-flash 会先占用一部分 token 做推理，太小时 content 是空的（踩过的坑）。
    格式错误抛 LLMFormatError，其余失败抛 LLMError。
    """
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
        choice = resp.json()["choices"][0]
        content = choice["message"]["content"]
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as e:
        raise LLMError(f"{type(e).__name__}: {e}") from e
    if choice.get("finish_reason") == "length":
        # 推理 token 也算在 max_tokens 里：推理用完额度时正文为空或写到一半，报清楚原因
        raise LLMFormatError(f"输出被截断（max_tokens={max_tokens} 不够，推理占掉了大部分）", truncated=True)
    try:
        data = first_json(content)
    except (ValueError, AttributeError) as e:          # 坏 JSON；content 为 None 时 .strip() 报 AttributeError
        raise LLMFormatError(f"{type(e).__name__}: {e}") from e
    if not isinstance(data, dict):
        raise LLMFormatError("返回的 JSON 不是对象")
    return data
