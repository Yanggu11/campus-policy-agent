"""调用大模型（OpenAI 兼容接口）。查询改写、回答生成、评判三个环节都走 chat_json，各用各的配置。

- 供应商白名单 PROVIDERS：只允许 DeepSeek 和千问，地址的主机名也要在白名单里，其他一律拒绝（不发请求）。
  两家都允许接触非公开文档（12-13 本人确认）；以后加别的供应商时 private_ok 默认 False，
  带非公开内容的调用会在发送前被拦下。
- 环节配置 role_config()：llm_preset 给三个环节定默认供应商，ROLE_PROVIDER / ROLE_MODEL / ROLE_THINKING 单独覆盖。
- 调用缓存 use_cache()：只给评测脚本用（/ask 不缓存）。键包含供应商、地址、模型、思考模式、系统提示、
  完整提示词、max_tokens、温度，任何一项变了都重新调用；只缓存成功解析的结果。
- 每次调用的用量记一条（collect()）：环节、供应商、接口实际返回的模型名、token、是否高峰时段、是否命中本地缓存。
"""
import hashlib
import json
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse

import httpx

from app.config import settings

ROLES = ("rewrite", "answer", "judge")
PRESETS = {"formal": "deepseek", "dev": "qwen"}
# 预设下各环节的思考模式（环节没单独设置时用）。12-13 实测（docs/decisions/008-llm-cost.md）：
# - dev 的改写关思考：开发集 55 题检索指标不变（Hit@6 都是 0.80，没进前 6 的题相同），费用少 91%，
#   单次从约 10 秒降到约 1.5 秒（开着会超过 8 秒的改写超时）
# - dev 的生成关思考：快速回归集 15 题要点覆盖 0.56（开思考 0.42），P50 延迟 5.8 秒（开思考 47 秒，还有超时）
# - 评判保持默认（开思考）：要逐句核对
PRESET_THINKING = {"formal": {}, "dev": {"rewrite": "off", "answer": "off"}}

# 供应商白名单。thinking：思考模式开 / 关时加进请求体的参数（两家的写法不同，见官方文档）。
# hosts 只列本人授权过的服务地址（12-13：DeepSeek 官方 API、千问 AI 平台）。授权按实际接收请求的地址算，
# 同名模型的其他平台或代理不算；阿里云百炼（dashscope.aliyuncs.com）不在授权里，本人 12-13 确认不加。
PROVIDERS = {
    "deepseek": {"hosts": {"api.deepseek.com"}, "private_ok": True,
                 "thinking": {"on": {"thinking": {"type": "enabled"}},
                              "off": {"thinking": {"type": "disabled"}}}},
    "qwen": {"hosts": {"maas.qianwenaiapi.com"}, "private_ok": True,
             "thinking": {"on": {"enable_thinking": True}, "off": {"enable_thinking": False}}},
}


class LLMError(Exception):
    """大模型调用失败：网络错误、超时、返回内容不是合法 JSON 等。调用方据此走兜底逻辑。"""


class LLMConfigError(LLMError):
    """配置不允许这次调用：供应商或地址不在白名单、思考模式写错、非公开内容发给不允许的供应商。请求不会发出。"""


class LLMGuardStop(RuntimeError):
    """正式评测执行保护主动触发的停发信号。

    刻意不继承 LLMError：避免被查询改写的 except LLMError 静默回退为术语表，
    或被回答生成的 except LLMError 吞掉后继续执行后续题位。未启用保护时永远不会抛出。
    """

    def __init__(self, reason: str, detail: dict | None = None):
        super().__init__(reason)
        self.reason = reason
        self.detail = dict(detail or {})


class LLMFormatError(LLMError):
    """接口调用成功，但模型输出的格式不对：坏 JSON、不是对象、输出被截断。

    只有这一类值得原样重试（Verifier 设计 V0）；超时和 HTTP 错误重试只会让 P95 翻倍。
    truncated=True 表示是 max_tokens 不够，重试时要加大额度。
    """

    def __init__(self, msg: str, truncated: bool = False):
        super().__init__(msg)
        self.truncated = truncated


@dataclass(frozen=True)
class RoleConfig:
    role: str
    provider: str
    base_url: str
    model: str
    api_key: str
    thinking: str          # default / on / off
    timeout: float

    def public(self) -> dict:
        """写进评测结果的配置（不含密钥）。"""
        return {"provider": self.provider, "host": urlparse(self.base_url).hostname, "model": self.model,
                "thinking": self.thinking}


def role_config(role: str) -> RoleConfig:
    """某个环节现在用哪家、哪个模型。不在白名单里的供应商或地址直接报错。"""
    if role not in ROLES:
        raise LLMConfigError(f"未知环节 {role}")
    provider = getattr(settings, f"{role}_provider") or PRESETS.get(settings.llm_preset)
    if provider not in PROVIDERS:
        raise LLMConfigError(f"{role} 的供应商 {provider!r} 不在白名单 {sorted(PROVIDERS)} 里"
                             f"（LLM_PRESET 只能是 {sorted(PRESETS)}）")
    base_url = getattr(settings, f"{provider}_base_url").rstrip("/")
    host = urlparse(base_url).hostname
    if urlparse(base_url).scheme != "https" or host not in PROVIDERS[provider]["hosts"]:
        raise LLMConfigError(f"{provider} 的地址 {base_url} 不在白名单里（只允许 https://{'/'.join(sorted(PROVIDERS[provider]['hosts']))}）")
    thinking = getattr(settings, f"{role}_thinking") or PRESET_THINKING.get(settings.llm_preset, {}).get(role, "default")
    if thinking not in ("default", "on", "off"):
        raise LLMConfigError(f"{role}_thinking 只能是 default / on / off，现在是 {thinking!r}")
    timeout = {"rewrite": settings.rewrite_timeout, "answer": settings.answer_timeout,
               "judge": settings.judge_timeout}[role]
    return RoleConfig(role, provider, base_url, getattr(settings, f"{role}_model") or getattr(settings, f"{provider}_model"),
                      getattr(settings, f"{provider}_api_key"), thinking, timeout)


def has_key(role: str) -> bool:
    """这个环节有没有可用的密钥（没有时改写只用术语表、生成只返回原文）。配置不合法按没有算。"""
    try:
        return bool(role_config(role).api_key)
    except LLMConfigError:
        return False


def llm_summary() -> dict:
    """三个环节当前的配置，写进评测结果和报告。"""
    out = {}
    for r in ROLES:
        try:
            out[r] = role_config(r).public()
        except LLMConfigError as e:
            out[r] = {"error": str(e)}
    return out


def check_private(cfg: RoleConfig, private: bool) -> None:
    """带非公开内容的调用，只能发给允许接触非公开文档的供应商（白名单里的 private_ok）。"""
    if private and not PROVIDERS[cfg.provider]["private_ok"]:
        raise LLMConfigError(f"{cfg.provider} 不允许接触非公开内容，{cfg.role} 这次调用没有发出")


def check_llm_config() -> None:
    """启动时检查三个环节的配置：供应商和地址都要在白名单里；开着 INCLUDE_PRIVATE 时，
    每个环节的供应商都要允许接触非公开文档。不合格抛 LLMConfigError，服务不启动。"""
    for r in ROLES:
        check_private(role_config(r), settings.include_private)


def request_body(cfg: RoleConfig, messages: list[dict], max_tokens: int, temperature: float) -> dict:
    body = {"model": cfg.model, "messages": messages, "response_format": {"type": "json_object"},
            "max_tokens": max_tokens, "temperature": temperature}
    if cfg.thinking != "default":
        body |= PROVIDERS[cfg.provider]["thinking"][cfg.thinking]
    return body


def request_body_tools(
    cfg: RoleConfig,
    messages: list[dict],
    max_tokens: int,
    temperature: float,
    *,
    tools: list[dict] | None = None,
    tool_choice: str | dict | None = None,
) -> dict:
    """构造标准 OpenAI 兼容 Function Calling 请求体（复用供应商白名单与思考参数）。"""
    body: dict = {
        "model": cfg.model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if tools:
        body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
    if cfg.thinking != "default":
        body |= PROVIDERS[cfg.provider]["thinking"][cfg.thinking]
    return body


@dataclass
class ToolChatResponse:
    """标准 Function Calling 单轮响应。"""
    content: str
    tool_calls: list[dict]
    finish_reason: str
    raw_message: dict


# ---------- 用量记录 ----------

_calls = 0
_collectors: ContextVar[tuple] = ContextVar("llm_collectors", default=())
BEIJING = timezone(timedelta(hours=8))


@contextmanager
def collect():
    """收集这段代码里每次大模型调用的用量和耗时：with collect() as calls: ...

    可以嵌套（外层也会收到）；用 ContextVar，接口并发时各请求互不干扰。
    每条：role / provider / request_model（请求的）/ model（接口返回的）/ thinking / prompt / completion / reasoning / cache_hit（token 数）、
    peak（DeepSeek 高峰时段）、seconds、cached（命中本地调用缓存，没有真的调用）、error（失败时）。"""
    rec: list[dict] = []
    tok = _collectors.set(_collectors.get() + (rec,))
    try:
        yield rec
    finally:
        _collectors.reset(tok)


def _record(entry: dict) -> None:
    for rec in _collectors.get():
        rec.append(entry)


def is_peak(provider: str, now: datetime | None = None) -> bool:
    """DeepSeek 高峰时段：北京时间周一到周五 9–12 点、14–18 点（法定节假日也算空闲，这里不处理，按工作日算）。"""
    if provider != "deepseek":
        return False
    t = (now or datetime.now(timezone.utc)).astimezone(BEIJING)
    return t.weekday() < 5 and (9 <= t.hour < 12 or 14 <= t.hour < 18)


def usage_entry(body: dict, seconds: float) -> dict:
    """两家的用量字段写法不同：DeepSeek 有 prompt_cache_hit_tokens，千问用 prompt_tokens_details.cached_tokens。"""
    u = body.get("usage") or {}
    hit = u.get("prompt_cache_hit_tokens")
    if hit is None:
        hit = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    return {"model": body.get("model"), "prompt": u.get("prompt_tokens"), "completion": u.get("completion_tokens"),
            "reasoning": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
            "cache_hit": hit, "seconds": round(seconds, 2)}


def call_count() -> int:
    """进程里一共调了几次大模型（含失败的，不含命中本地缓存的）。评测用来算每题平均调用次数。"""
    return _calls


# ---------- 调用缓存（只给评测脚本用） ----------

CACHE_FORMAT = 1         # 缓存条目的格式；改了存法就加一，旧缓存全部失效


class CallCache:
    """按完整请求缓存模型输出。每个环节一个 JSONL 文件，追加写。只缓存成功解析成 JSON 对象的输出。"""

    def __init__(self, folder: Path, roles: set[str]):
        self.folder, self.roles = folder, roles
        self.data: dict[str, dict] = {}
        self.hits = {r: 0 for r in ROLES}
        self.misses = {r: 0 for r in ROLES}
        for r in roles:
            p = folder / f"{r}.jsonl"
            if p.exists():
                for line in p.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        e = json.loads(line)
                        self.data[e["key"]] = e

    @staticmethod
    def key(cfg: RoleConfig, body: dict) -> str:
        # 用请求体本身（模型、消息、思考参数、max_tokens、温度、输出格式）加地址和缓存格式，不含密钥
        raw = json.dumps({"v": CACHE_FORMAT, "host": urlparse(cfg.base_url).hostname, "body": body},
                         ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, role: str, key: str, check=None) -> dict | None:
        """check：调用方的必要字段校验。旧条目通不过（12-13 以前存进去的空 JSON 等）就当作没有，重新请求。"""
        if role not in self.roles:
            return None
        e = self.data.get(key)
        if e is not None and check is not None and invalid_output(e["content"], check):
            e = None
        (self.hits if e else self.misses)[role] += 1
        return e

    def put(self, role: str, key: str, content: str, usage: dict) -> None:
        if role not in self.roles:
            return
        e = {"key": key, "role": role, "content": content, "usage": usage,
             "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        self.data[key] = e
        self.folder.mkdir(parents=True, exist_ok=True)
        with (self.folder / f"{role}.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")


_cache: CallCache | None = None
_bypass_cache: ContextVar[bool] = ContextVar("llm_bypass_cache", default=False)
_request_guard: ContextVar[object | None] = ContextVar("llm_request_guard", default=None)


@contextmanager
def use_request_guard(guard):
    """在当前线程/协程上下文内启用请求级执行保护（默认 None；未启用时行为与原实现完全一致）。"""
    tok = _request_guard.set(guard)
    try:
        yield guard
    finally:
        _request_guard.reset(tok)


@contextmanager
def bypass_cache():
    """在当前协程/线程上下文内禁用本地调用缓存（不修改全局 _cache，线程安全）。"""
    tok = _bypass_cache.set(True)
    try:
        yield
    finally:
        _bypass_cache.reset(tok)


@contextmanager
def use_cache(folder: Path, roles: set[str]):
    """评测脚本里打开调用缓存：with use_cache(dir, {"answer", "judge"}) as c: ...  roles 为空时等于不开。"""
    global _cache
    old = _cache
    _cache = CallCache(folder, set(roles)) if roles else None
    try:
        yield _cache
    finally:
        _cache = old


# ---------- 调用 ----------

def invalid_output(content: str, check) -> str | None:
    """缓存条目的内容通不过校验时返回原因。"""
    try:
        data = first_json(content)
    except (ValueError, AttributeError) as e:
        return f"{type(e).__name__}"
    return "不是 JSON 对象" if not isinstance(data, dict) else check(data)


def chat_json(prompt: str, *, role: str = "answer", system: str | None = None, max_tokens: int = 400,
              timeout: float | None = None, temperature: float = 0.0, private: bool = False,
              check=None) -> dict:
    """发一轮对话，要求返回 JSON 对象。role 决定用哪家的哪个模型；timeout 不传时用该环节的超时。

    max_tokens 不能太小：DeepSeek 的推理 token 算在 max_tokens 里，太小时 content 是空的（踩过的坑）。
    private：这次调用带了非公开内容，发送前检查供应商是否允许。
    check(data) -> 原因或 None：必要字段校验（空 JSON、缺字段）。通不过算格式错误（LLMFormatError，调用方会重试），
    不写进缓存；缓存里通不过的旧条目也不用。
    格式错误抛 LLMFormatError，配置不允许抛 LLMConfigError，其余失败抛 LLMError。
    """
    global _calls
    cfg = role_config(role)
    check_private(cfg, private)
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    body = request_body(cfg, messages, max_tokens, temperature)
    base = {"role": role, "provider": cfg.provider, "request_model": cfg.model, "thinking": cfg.thinking}

    guard = _request_guard.get()
    key = None
    if guard is None and not _bypass_cache.get() and _cache is not None and role in _cache.roles:
        key = CallCache.key(cfg, body)
        hit = _cache.get(role, key, check)
        if hit:
            _record(base | hit["usage"] | {"seconds": 0.0, "cached": True})
            return first_json(hit["content"])

    url = f"{cfg.base_url}/chat/completions"
    guard_token = guard.before_send(cfg=cfg, url=url, body=body, private=private) if guard is not None else None

    _calls += 1
    t0 = time.perf_counter()
    peak = is_peak(cfg.provider)
    try:
        resp = httpx.post(url,
                          headers={"Authorization": f"Bearer {cfg.api_key}"},
                          json=body, timeout=cfg.timeout if timeout is None else timeout)
        resp.raise_for_status()
        data_body = resp.json()
        choice = data_body["choices"][0]
        content = choice["message"]["content"]
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as e:
        err_entry = base | {"seconds": round(time.perf_counter() - t0, 2), "peak": peak, "error": type(e).__name__}
        _record(err_entry)
        if guard is not None:
            guard.on_error(guard_token, exc=e, entry=err_entry)
        raise LLMError(f"{type(e).__name__}: {e}") from e
    entry = base | usage_entry(data_body, time.perf_counter() - t0) | {"peak": peak}
    _record(entry)
    if guard is not None:
        guard.after_receive(guard_token, data_body=data_body, entry=entry, finish_reason=choice.get("finish_reason"))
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
        entry["error"] = "not_object"
        raise LLMFormatError("返回的 JSON 不是对象")
    reason = check(data) if check else None
    if reason:
        entry["error"] = "invalid"
        raise LLMFormatError(f"输出缺必要字段：{reason}")
    if key is not None:
        _cache.put(role, key, content, {k: v for k, v in entry.items()
                                        if k in ("model", "prompt", "completion", "reasoning", "cache_hit", "peak")})
    return data


def chat_with_tools(
    messages: list[dict],
    *,
    tools: list[dict] | None = None,
    tool_choice: str | dict | None = "auto",
    role: str = "answer",
    max_tokens: int = 400,
    timeout: float | None = None,
    temperature: float = 0.0,
    private: bool = False,
) -> ToolChatResponse:
    """发一轮支持标准 Function Calling 的对话，解析 content 与 tool_calls。

    严格复用 role_config 白名单、check_private 非公开隔离、collect() 用量记账与异常语义。
    """
    global _calls
    cfg = role_config(role)
    check_private(cfg, private)
    body = request_body_tools(
        cfg,
        messages,
        max_tokens,
        temperature,
        tools=tools,
        tool_choice=tool_choice if tools else None,
    )
    base = {"role": role, "provider": cfg.provider, "request_model": cfg.model, "thinking": cfg.thinking}
    guard = _request_guard.get()
    if guard is not None:
        raise LLMGuardStop("function_calling_forbidden_under_formal_guard", {"role": role})

    _calls += 1
    t0 = time.perf_counter()
    peak = is_peak(cfg.provider)
    try:
        resp = httpx.post(
            f"{cfg.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {cfg.api_key}"},
            json=body,
            timeout=cfg.timeout if timeout is None else timeout,
        )
        resp.raise_for_status()
        data_body = resp.json()
        choice = data_body["choices"][0]
        msg = choice["message"]
        if not isinstance(msg, dict):
            raise TypeError("choice.message 不是对象")
        raw_content = msg.get("content")
        content = raw_content if isinstance(raw_content, str) else ""
        raw_tcs = msg.get("tool_calls")
        tool_calls = list(raw_tcs) if isinstance(raw_tcs, list) else []
        finish_reason = str(choice.get("finish_reason") or "")
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as e:
        _record(base | {"seconds": round(time.perf_counter() - t0, 2), "peak": peak, "error": type(e).__name__})
        raise LLMError(f"{type(e).__name__}: {e}") from e

    entry = base | usage_entry(data_body, time.perf_counter() - t0) | {"peak": peak}
    _record(entry)
    if finish_reason == "length":
        entry["error"] = "truncated"
        raise LLMFormatError(f"输出被截断（max_tokens={max_tokens} 不够，推理占掉了大部分）", truncated=True)
    return ToolChatResponse(content=content, tool_calls=tool_calls, finish_reason=finish_reason, raw_message=msg)


def first_json(content: str):
    """解析第一个 JSON 值。模型偶尔在一个对象后面再写一个（12-10 dev-025："Extra data"），后面的不要。"""
    data, _ = json.JSONDecoder().raw_decode(content.strip())
    return data
