"""调用大模型（DeepSeek，OpenAI 兼容接口）。查询改写和回答生成共用这一个函数。"""
import json

import httpx

from app.config import settings


class LLMError(Exception):
    """大模型调用失败：网络错误、超时、返回内容不是合法 JSON 等。调用方据此走兜底逻辑。"""


def chat_json(prompt: str, *, system: str | None = None, max_tokens: int = 400, timeout: float = 8.0) -> dict:
    """发一轮对话，要求返回 JSON 对象。

    max_tokens 不能太小：deepseek-v4-flash 会先占用一部分 token 做推理，太小时 content 是空的（踩过的坑）。
    """
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    try:
        resp = httpx.post(
            f"{settings.deepseek_base_url}/chat/completions",
            headers={"Authorization": f"Bearer {settings.deepseek_api_key}"},
            json={"model": settings.deepseek_model, "messages": messages,
                  "response_format": {"type": "json_object"},
                  "max_tokens": max_tokens, "temperature": 0},
            timeout=timeout,
        )
        resp.raise_for_status()
        data = json.loads(resp.json()["choices"][0]["message"]["content"])
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as e:
        raise LLMError(f"{type(e).__name__}: {e}") from e
    if not isinstance(data, dict):
        raise LLMError("返回的 JSON 不是对象")
    return data
