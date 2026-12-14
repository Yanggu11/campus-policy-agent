"""多轮评测的离线运行支持：网络闸门、只读调用缓存、确定性模拟模型（0 元）。

三种运行方式（run_multiturn.py 的 --mode）：
- sim：模拟模型。httpx.post 被替换成一个确定性的假接口，改写、生成、评判都由它回答；
  整条调用链（chat_json、用量记录、费用折算、会话、追问）照常执行。只验证程序流程和指标计算，
  不能当作真实模型的质量结论。模拟模型不读标注：补全问句只是"上一问 + 这一句"的机械拼接。
- replay：只读回放已有调用缓存。命中缓存照常用，没命中的请求被网络闸门拦下并记数，不会发出，
  也不会写回缓存。有缺失的轮次在结果里标出，不拿兜底结果冒充真实改写。
- live：真实调用。只有显式 --mode live 才走到，其余两种模式绝不会有网络请求。

闸门放在 httpx.post 这一层：不管上层代码怎么走，请求都发不出去。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable
from unittest import mock

import httpx

from app import llm
from app.config import settings


class _Resp:
    """够 chat_json 用的假响应。"""

    def __init__(self, body: dict):
        self._body = body
        self.status_code = 200

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._body


def infer_role(body: dict) -> str:
    """从请求体看是哪个环节：评判的系统提示以'你是严格的评审'开头；改写的提示以'你是检索助手'开头；其余是生成。"""
    msgs = body.get("messages") or []
    system = next((m["content"] for m in msgs if m.get("role") == "system"), "")
    user = next((m["content"] for m in reversed(msgs) if m.get("role") == "user"), "")
    if system.startswith("你是严格的评审"):
        return "judge"
    if user.startswith("你是检索助手"):          # 单轮和带历史的改写提示都以这句开头
        return "rewrite"
    return "answer"


class NetworkGuard:
    """替换 httpx.post。handler 不为 None 时由它给出响应（模拟模型）；为 None 时一律拦截（只读回放）。"""

    def __init__(self, handler: Callable[[dict, str], dict] | None = None):
        self.handler = handler
        self.blocked: list[dict] = []          # 被拦下的请求：只记环节，不记请求内容和密钥
        self.simulated: list[str] = []

    def __call__(self, url, *, headers=None, json=None, timeout=None, **kw):     # noqa: A002 与 httpx.post 的参数名一致
        role = infer_role(json or {})
        if self.handler is None:
            self.blocked.append({"role": role})
            raise httpx.ConnectError("离线回放：没有命中调用缓存，请求已被拦下，没有发出")
        self.simulated.append(role)
        return _Resp(self.handler(json or {}, role))

    def blocked_by_role(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for b in self.blocked:
            out[b["role"]] = out.get(b["role"], 0) + 1
        return out


class ReadOnlyCallCache(llm.CallCache):
    """只读调用缓存：命中照常，put 什么都不写，不污染历史缓存。"""

    def put(self, role: str, key: str, content: str, usage: dict) -> None:
        return None


@contextmanager
def offline(mode: str, cache_dir=None, roles: set[str] | None = None, handler=None):
    """sim / replay 的运行环境。进来时装上网络闸门（和只读缓存），出去时全部还原。

    keys：改写、生成、评判没有配置密钥时，代码会跳过大模型调用（也就走不到调用缓存）。
    这里临时放一个占位值，让调用链完整走到闸门；占位值不会离开本进程，请求在 httpx 这一层就被拦下。
    """
    assert mode in ("sim", "replay"), mode
    guard = NetworkGuard(handler if mode == "sim" else None)
    saved = {k: getattr(settings, k) for k in ("deepseek_api_key", "qwen_api_key")}
    old_hf = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"                      # 向量模型只用本机已有的，不联网下载
    try:
        for k in saved:
            if not saved[k]:
                setattr(settings, k, "offline-placeholder")
        with mock.patch.object(httpx, "post", guard):
            if mode == "replay":
                folder = Path(cache_dir) if cache_dir else Path("/nonexistent/llm-cache")      # 没有缓存目录：全部算未命中
                with mock.patch.object(llm, "CallCache", ReadOnlyCallCache), \
                        llm.use_cache(folder, roles or set(llm.ROLES)) as cc:
                    yield guard, cc
            else:
                with llm.use_cache(cache_dir or ".", set()) as cc:        # 模拟结果不进任何缓存
                    yield guard, cc
    finally:
        for k, v in saved.items():
            setattr(settings, k, v)
        if old_hf is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = old_hf


# ---------- 确定性模拟模型 ----------

_HIST = re.compile(r"上一问：(?P<prev>.*)\n已知条件：(?P<slots>.*)\n\n当前问题：(?P<cur>.*)$", re.S)


def _usage(prompt: str, out: str) -> dict:
    p, c = max(1, len(prompt) // 2), max(1, len(out) // 2)
    return {"prompt_tokens": p, "completion_tokens": c, "prompt_tokens_details": {"cached_tokens": 0}}


def simulated_model(body: dict, role: str) -> dict:
    """确定性、不读标注的模拟模型。

    改写：单轮提示给原句加语言后缀当作变体；带历史的提示把"上一问 + 当前问题"机械拼接成补全问句，
    当前问题很短（紧凑字符 ≤ 14）才算用了上文。这是个故意很笨的模型，它的补全对错只由规则决定，不看标注。
    生成：资料里有 [1] 就答"（模拟回答）… [1]"，没有就拒答；评判：每个要点都算覆盖、引用都算支持。
    """
    msgs = body.get("messages") or []
    prompt = next((m["content"] for m in reversed(msgs) if m.get("role") == "user"), "")
    if role == "rewrite":
        h = _HIST.search(prompt)
        if h:
            cur, prev = h["cur"].strip(), h["prev"].strip()
            uses = len(re.sub(r"[\s?？!！,，.。]", "", cur)) <= 14
            standalone = f"{prev} {cur}" if uses else cur
            data = {"standalone": standalone, "uses_history": uses,
                    "queries": [{"fr": f"{standalone} [fr]", "en": f"{standalone} [en]"}]}
        else:
            q = prompt.rsplit("\n问题：", 1)[-1].strip()
            data = {"queries": [{"fr": f"{q} [fr]", "en": f"{q} [en]"}]}
    elif role == "judge":
        pts = re.search(r"【参考要点】\n(.*?)(?:\n\n【|$)", prompt, re.S)
        points = [x[2:].strip() for x in (pts.group(1).splitlines() if pts else []) if x.startswith("- ") and "（无）" not in x]
        miss = re.search(r"【资料里没有的点】\n(.*)$", prompt, re.S)
        missing = [x[2:].strip() for x in (miss.group(1).splitlines() if miss else []) if x.startswith("- ")]
        data = {"claims": [{"text": "（模拟）", "citations": [1], "supported": True, "grounded": True, "reason": "模拟评判"}],
                "points": [{"point": p, "covered": True} for p in points]}
        if missing:
            data["missing"] = [{"point": m, "status": "stated_missing"} for m in missing]
    else:
        has_src = "[1] 出处：" in prompt
        data = {"found": has_src, "answer": "（模拟回答）资料中有相关说明 [1]" if has_src else "",
                "sufficiency": "full" if has_src else "none", "missing": []}
    content = json.dumps(data, ensure_ascii=False)
    return {"choices": [{"message": {"content": content}, "finish_reason": "stop"}], "model": "simulated-model",
            "usage": _usage(prompt, content)}


def sim_signature() -> str:
    """模拟模型的版本摘要，写进结果文件：改了模拟规则，结果不能和旧的混着比。"""
    import inspect
    return hashlib.sha256(inspect.getsource(simulated_model).encode("utf-8")).hexdigest()[:10]
