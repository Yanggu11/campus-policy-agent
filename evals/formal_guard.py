"""T16 正式单轮评测执行保护：授权唯一绑定、定点数逐次预留、协议与用量核查、单写入锁与崩溃安全账本。

设计要点（严格对齐 docs/formal-evaluation-plan.md 第 5 节与 TASKS.md）：
1. 通过 app.llm.use_request_guard() 直接挂接实际 chat_json 发送边界（未启用时零影响）。
2. 所有金额运算全程使用 decimal.Decimal（最小计价单位 1e-8 元），严禁用 float、历史均值或四舍五入展示值扣款。
3. 同一 authorization_id 通过本机授权注册锁（AuthRegistryLock，默认位于 Git 忽略目录 out/.formal_auth_registry/，
   可通过 FORMAL_AUTH_REGISTRY_DIR 覆盖）绑定唯一运行目录与身份摘要：复制授权文件、更换目录、双进程并发均不能重置预算；
   每次续跑需独立未用过的 resume_authorization_id 并沿用累计账本（不可反复套用同一续跑确认）。
   （安全范围声明：此机制为单机本地防误用保护，不替代远端密钥治理或跨主机分布式锁。）
4. 每次发送前校验：官方 HTTPS 目的地址、供应商/模型/思考参数、公开权限、北京时间窗（默认 19:00–次日 08:00 前）、
   保守输入上界（UTF-8 字节上界 + 256 估算封装余量，消息结构不可界定时零发送即停）、共享 A/C 剩余次数与金额预留；
   按请求类别（query_rewrite / answer_initial / format_retry / supplement_answer / targeted_rewrite）逐次落盘 pending fsync。
5. 返回后严格校验协议结构、返回模型名、finish_reason（仅允许 stop / length）、prompt/completion 上下界、
   total_tokens 与分项一致性；异常一律保留 raw_usage 与待核状态，区分可信结算与未知预留，立即抛 LLMGuardStop 停发。
6. 独立隔离运行目录 + fcntl.flock 排他非阻塞单写入锁；run / status / resume / export / reveal 共用 inspect_run_dir，
   逐行复算预留与结算费用、核对题位与请求对应关系、核验完成封签与前后索引摘要，拒绝删行、篡改、错配与缺失终态。
"""
from __future__ import annotations

from collections import Counter
import fcntl
import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from app.agent.single_turn import (
    FORMAL_ANSWER_HOST,
    FORMAL_ANSWER_MAX_TOKENS,
    FORMAL_ANSWER_MODEL,
    FORMAL_ANSWER_PROVIDER,
    FORMAL_ANSWER_THINKING,
    FORMAL_EMBEDDING_MODEL,
    INDEX_DIGEST_FORMAT,
    prompt_sha256,
)
from app.answer import RETRY_TEMPERATURE, SYSTEM, SYSTEM_V1, SYSTEM_V1_SHORT
from app.llm import LLMGuardStop, RoleConfig
from app.retrieval.rewrite import PROMPT as REWRITE_PROMPT, REWRITE_MAX_TOKENS

BEIJING = timezone(timedelta(hours=8))
MILLION = Decimal("1000000")
MIN_PRICE_UNIT = Decimal("0.00000001")  # 1e-8 元（DeepSeek 缓存命中价 0.02/1e6 = 2e-8 元的约数）

# 保守输入上界封装余量（工程估算，非供应商精确计数）：用于覆盖角色标记、BOS/EOS、JSON 响应格式系统封装。
# 若消息结构异常无法应用 UTF-8 字节上界估算，或实际返回 prompt_tokens 超过核准上界，均立即止损停发。
WRAPPER_OVERHEAD_TOKENS = 256

ALLOWED_REWRITE_MAX_TOKENS = frozenset({REWRITE_MAX_TOKENS})
ALLOWED_ANSWER_MAX_TOKENS = frozenset({FORMAL_ANSWER_MAX_TOKENS, int(FORMAL_ANSWER_MAX_TOKENS * 1.5)})
ALLOWED_TEMPERATURES = (0.0, RETRY_TEMPERATURE)
ALLOWED_FINISH_REASONS = frozenset({"stop", "length"})
ALLOWED_REQUEST_BODY_KEYS = frozenset({
    "model", "messages", "response_format", "max_tokens", "temperature", "thinking", "enable_thinking",
})
ALLOWED_MESSAGE_ROLES = frozenset({"system", "user", "assistant"})

# 正式方案草案第 5 节强制限定：北京时间 19:00 至次日 08:00 前，授权文件不得放宽时段
FORMAL_BEIJING_WINDOW_START_HOUR = 19
FORMAL_BEIJING_WINDOW_END_HOUR = 8
OFFPEAK_BEIJING_HOURS = frozenset(range(FORMAL_BEIJING_WINDOW_START_HOUR, 24)) | frozenset(range(0, FORMAL_BEIJING_WINDOW_END_HOUR))

CALL_KINDS = (
    "query_rewrite",
    "answer_initial",
    "format_retry",
    "supplement_answer",
    "targeted_rewrite",
)
CALL_KINDS_SET = frozenset(CALL_KINDS)

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_COMMIT40_RE = re.compile(r"^[0-9a-f]{40}$")
_HISTORICAL_AUTH_RE = re.compile(r"^(?:e48|e49)(?:$|[-_\s])", re.IGNORECASE)
_PLACEHOLDER_MARKERS = ("tbd", "todo", "placeholder", "待填", "待签", "未批准", "______")

_REPO_ROOT = Path(__file__).resolve().parent.parent
# 同机固定授权注册位置（不接受运行期环境变量覆盖；单测隔离仅通过显式注入替身修改此路径或传 registry_dir）
_AUTH_REGISTRY_DIR = _REPO_ROOT / "out" / ".formal_auth_registry"
_TRACKED_RESULTS_DIR = (_REPO_ROOT / "evals" / "results").resolve()


class FormalConfigError(ValueError):
    """正式评测授权、输入集、配置或环境前置核验失败（首次外发前拒绝）。"""


class FormalLockError(RuntimeError):
    """运行目录或授权标识已被其他写入进程占用，禁止并发重复启动。"""


class FormalRecoveryError(RuntimeError):
    """运行目录损坏、身份不符、账本篡改、进度回退、注册缺失、存在未结/半完成题位或缺少显式续跑确认。"""


def auth_registry_dir() -> Path:
    """返回同机固定的授权注册目录（不受环境变量覆盖）。"""
    return _AUTH_REGISTRY_DIR


def _window_hours(start_hour: int, end_hour: int) -> set[int]:
    if start_hour > end_hour:
        return set(range(start_hour, 24)) | set(range(0, end_hour))
    return set(range(start_hour, end_hour))


def file_sha256_bytes(path: Path) -> str:
    """计算文件精确字节 SHA256；文件不存在时返回空字节串的 SHA256。"""
    if not path.exists():
        return hashlib.sha256(b"").hexdigest()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_decimal(value: Any, *, field_name: str, allow_zero: bool = False) -> Decimal:
    """严格解析非负有限定点数，拒绝 bool / float 精度漂移陷阱（建议传字符串）及 NaN/Inf。"""
    if isinstance(value, bool) or value is None:
        raise FormalConfigError(f"{field_name} 必须是合法定点数字符串，不能为 {value!r}")
    if isinstance(value, float):
        raise FormalConfigError(f"{field_name} 请以十进制字符串提供金额或单价，禁止浮点数：{value!r}")
    try:
        d = Decimal(str(value).strip())
    except (InvalidOperation, ValueError) as exc:
        raise FormalConfigError(f"{field_name} 不是合法十进制定点数：{value!r}") from exc
    if not d.is_finite():
        raise FormalConfigError(f"{field_name} 必须是有限定点数：{value!r}")
    if allow_zero:
        if d < 0:
            raise FormalConfigError(f"{field_name} 不能为负数：{d}")
    else:
        if d <= 0:
            raise FormalConfigError(f"{field_name} 必须大于 0：{d}")
    return d


def fmt_decimal(d: Decimal) -> str:
    """规范化十进制输出（去掉科学计数法，保留完整精确小数位，不做展示四舍五入截断）。"""
    norm = d.normalize()
    s = format(norm, "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s or "0"


def canonical_json_sha256(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def current_prompt_sha256s() -> dict[str, str]:
    """实时计算当前代码四份静态提示词的完整 64 位 UTF-8 SHA256。"""
    return {
        "SYSTEM": prompt_sha256(SYSTEM),
        "SYSTEM_V1": prompt_sha256(SYSTEM_V1),
        "SYSTEM_V1_SHORT": prompt_sha256(SYSTEM_V1_SHORT),
        "REWRITE_PROMPT": prompt_sha256(REWRITE_PROMPT),
    }


def estimate_input_upper_bound(messages: list[dict[str, Any]]) -> int:
    """基于 UTF-8 字节上界与 256 估算封装余量计算本次请求的保守输入 token 上界。

    依据与局限（见 docs/formal-evaluation-checks.md）：
    - 字节级 BPE 分词器（含 DeepSeek / tiktoken）对纯文本 UTF-8 字节序列最多产出 1 token / byte；
    - 仅接受严格纯文本消息列表（role in {system,user,assistant} 且 content 为 str），
      任何非文本/多模态/未知字段均视为无法给出可信上界而立即拒发；
    - WRAPPER_OVERHEAD_TOKENS (256) 是聊天模板与 JSON 封装的工程估算余量，并非供应商精确计数，
      因此收到响应后仍会用实际 prompt_tokens <= approved_input_upper_bound 复验并止损。
    """
    if not isinstance(messages, list) or not messages:
        raise LLMGuardStop("invalid_messages_for_upper_bound")
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise LLMGuardStop("cannot_bound_non_dict_message", {"index": idx})
        if set(msg.keys()) != {"role", "content"}:
            raise LLMGuardStop("cannot_bound_unexpected_message_keys", {"index": idx})
        if msg.get("role") not in ALLOWED_MESSAGE_ROLES or not isinstance(msg.get("content"), str):
            raise LLMGuardStop("cannot_bound_non_text_message", {"index": idx})
    raw_bytes = json.dumps(messages, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return len(raw_bytes) + WRAPPER_OVERHEAD_TOKENS


def classify_request_call_kind(
    *,
    role: str,
    body: dict[str, Any],
    prior_slot_digests: list[dict[str, Any]],
) -> str:
    """在不改动业务提示词与请求体的前提下，精确区分每笔真实请求的类别：
    query_rewrite / answer_initial / format_retry / supplement_answer / targeted_rewrite。
    """
    if role == "rewrite":
        return "query_rewrite"
    temp = body.get("temperature")
    if temp == RETRY_TEMPERATURE:
        return "format_retry"
    messages = body.get("messages") or []
    sys_content = messages[0].get("content", "") if messages and messages[0].get("role") == "system" else ""
    user_content = messages[-1].get("content", "") if messages else ""
    if "\n\n【你上一次的回答】\n" in user_content and "\n\n【需要修改的地方】\n" in user_content:
        return "targeted_rewrite"
    if sys_content == SYSTEM_V1_SHORT:
        return "supplement_answer"
    if any(d.get("call_kind") == "answer_initial" for d in prior_slot_digests):
        return "supplement_answer"
    return "answer_initial"


def compute_reservation_rmb(
    *,
    approved_input_upper_bound: int,
    max_tokens: int,
    miss_rate_per_million: Decimal,
    output_rate_per_million: Decimal,
) -> Decimal:
    """按核准输入上界（全未命中价）+ 本次 max_tokens（输出价）计算精确 Decimal 预留金额。

    核对草案示例（approved_input_upper_bound=32768, miss=1.0, output=4.0）：
    - 改写 max_tokens=600  -> 0.035168 元
    - 首答 max_tokens=3000 -> 0.044768 元
    - 截断重试 max_tokens=4500 -> 0.050768 元
    """
    if approved_input_upper_bound <= 0 or max_tokens <= 0:
        raise LLMGuardStop("invalid_reservation_token_bounds", {
            "approved_input_upper_bound": approved_input_upper_bound,
            "max_tokens": max_tokens,
        })
    return (
        Decimal(approved_input_upper_bound) * miss_rate_per_million
        + Decimal(max_tokens) * output_rate_per_million
    ) / MILLION


def settle_call_cost_rmb(
    *,
    prompt_tokens: int,
    cache_hit_tokens: int | None,
    completion_tokens: int,
    miss_rate_per_million: Decimal,
    hit_rate_per_million: Decimal,
    output_rate_per_million: Decimal,
) -> tuple[Decimal, bool]:
    """按精确 Decimal 结算单次真实请求费用；缓存优惠不明或越界一律按未命中价结算。

    返回 (exact_cost_rmb, cache_hit_priced_as_miss)。
    """
    valid_hit = (
        type(cache_hit_tokens) is int
        and 0 <= cache_hit_tokens <= prompt_tokens
    )
    if valid_hit:
        hit = cache_hit_tokens
        miss = prompt_tokens - hit
        cost_rmb = (
            Decimal(hit) * hit_rate_per_million
            + Decimal(miss) * miss_rate_per_million
            + Decimal(completion_tokens) * output_rate_per_million
        ) / MILLION
        return cost_rmb, False
    cost_rmb = (
        Decimal(prompt_tokens) * miss_rate_per_million
        + Decimal(completion_tokens) * output_rate_per_million
    ) / MILLION
    return cost_rmb, True


def is_within_beijing_window(now_utc: datetime, start_hour: int, end_hour: int) -> bool:
    """检查当前 UTC 时间折算为北京时间后是否位于允许窗口 [start_hour:00, end_hour:00)。"""
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    bj = now_utc.astimezone(BEIJING)
    if start_hour > end_hour:
        return bj.hour >= start_hour or bj.hour < end_hour
    return start_hour <= bj.hour < end_hour


def _reject_placeholder(val: Any, field_name: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise FormalConfigError(f"授权文件缺少非空字段：{field_name}")
    s = val.strip()
    low = s.lower()
    if any(p in low for p in _PLACEHOLDER_MARKERS):
        raise FormalConfigError(f"授权字段 {field_name} 包含未签署占位符：{s!r}")
    return s


@dataclass(frozen=True)
class FormalAuthorization:
    """经负责人签署的正式单轮配对评测单轮许可（无默认值、拒绝历史授权与建议额度占位）。"""

    authorization_id: str
    approved_by: str
    approved_at: str
    scope: str
    include_private: bool
    expected_commit: str
    dataset_sha256: str
    expected_n_items: int
    index_digest_v2: str
    embedding_model: str
    provider: str
    host: str
    model: str
    thinking: str
    prompt_sha256: dict[str, str]
    miss_rate_per_million: Decimal
    hit_rate_per_million: Decimal
    output_rate_per_million: Decimal
    approved_input_upper_bound: int
    window_start_hour: int
    window_end_hour: int
    max_calls: int
    max_cost_rmb: Decimal
    execution_seed: int
    resume_authorization_id: str = ""
    bound_run_dir: str = ""

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "FormalAuthorization":
        if not isinstance(raw, dict):
            raise FormalConfigError("授权文件顶层必须是 JSON 对象")

        auth_id = _reject_placeholder(raw.get("authorization_id"), "authorization_id")
        if _HISTORICAL_AUTH_RE.match(auth_id):
            raise FormalConfigError(f"禁止复用历史实验授权（{auth_id}），必须提供本次正式评测独立授权")
        approved_by = _reject_placeholder(raw.get("approved_by"), "approved_by")
        approved_at = _reject_placeholder(raw.get("approved_at"), "approved_at")
        scope = _reject_placeholder(raw.get("scope"), "scope")
        if scope != "formal_single_turn_public_only":
            raise FormalConfigError(f"授权范围不符：仅允许 'formal_single_turn_public_only'，当前为 {scope!r}")

        if raw.get("include_private") is not False:
            raise FormalConfigError("正式单轮授权必须显式声明 include_private=false")

        expected_commit = _reject_placeholder(raw.get("expected_commit"), "expected_commit").lower()
        if not _COMMIT40_RE.fullmatch(expected_commit):
            raise FormalConfigError(
                f"expected_commit 必须为完整 40 位小写 Git 提交 SHA（拒绝短前缀）：{expected_commit!r}"
            )

        dataset_sha = _reject_placeholder(raw.get("dataset_sha256"), "dataset_sha256").lower()
        if not _HEX64_RE.fullmatch(dataset_sha):
            raise FormalConfigError("dataset_sha256 必须为完整 64 位小写十六进制 SHA256")

        n_items = raw.get("expected_n_items")
        if type(n_items) is not int or n_items < 1:
            raise FormalConfigError(f"expected_n_items 必须为正整数，当前为 {n_items!r}")

        index_v2 = _reject_placeholder(raw.get("index_digest_v2"), "index_digest_v2").lower()
        if not _HEX64_RE.fullmatch(index_v2):
            raise FormalConfigError("index_digest_v2 必须为完整 64 位 single_turn_index_v2 SHA256（拒绝前缀或空值）")

        emb_model = _reject_placeholder(raw.get("embedding_model"), "embedding_model")
        if emb_model != FORMAL_EMBEDDING_MODEL:
            raise FormalConfigError(f"embedding_model 不符：期望 {FORMAL_EMBEDDING_MODEL}，当前为 {emb_model}")

        provider = _reject_placeholder(raw.get("provider"), "provider")
        host = _reject_placeholder(raw.get("host"), "host")
        model = _reject_placeholder(raw.get("model"), "model")
        thinking = _reject_placeholder(raw.get("thinking"), "thinking")
        if provider != FORMAL_ANSWER_PROVIDER or host != FORMAL_ANSWER_HOST:
            raise FormalConfigError(
                f"模型供应商/官方地址不符：期望 {FORMAL_ANSWER_PROVIDER}@{FORMAL_ANSWER_HOST}，当前 {provider}@{host}"
            )
        if model != FORMAL_ANSWER_MODEL:
            raise FormalConfigError(f"模型名不符：期望 {FORMAL_ANSWER_MODEL}，当前 {model}")
        if thinking != FORMAL_ANSWER_THINKING:
            raise FormalConfigError(f"思考模式不符：期望 {FORMAL_ANSWER_THINKING}，当前 {thinking}")

        prompts = raw.get("prompt_sha256")
        if not isinstance(prompts, dict):
            raise FormalConfigError("授权文件缺少 prompt_sha256 字典（需含 4 份提示词完整 64 位 SHA256）")
        live_prompts = current_prompt_sha256s()
        cleaned_prompts: dict[str, str] = {}
        for k, live_sha in live_prompts.items():
            got = _reject_placeholder(prompts.get(k), f"prompt_sha256.{k}").lower()
            if not _HEX64_RE.fullmatch(got):
                raise FormalConfigError(f"prompt_sha256.{k} 必须为完整 64 位 SHA256")
            if got != live_sha:
                raise FormalConfigError(
                    f"提示词 {k} SHA256 与当前代码不符：授权 {got[:12]}，代码 {live_sha[:12]}"
                )
            cleaned_prompts[k] = got

        pricing = raw.get("pricing_per_million")
        if not isinstance(pricing, dict):
            raise FormalConfigError("授权文件缺少 pricing_per_million（miss / hit / output）")
        miss_rate = parse_decimal(pricing.get("miss"), field_name="pricing_per_million.miss")
        hit_rate = parse_decimal(pricing.get("hit"), field_name="pricing_per_million.hit", allow_zero=True)
        out_rate = parse_decimal(pricing.get("output"), field_name="pricing_per_million.output")
        if hit_rate > miss_rate:
            raise FormalConfigError("pricing_per_million.hit 不得高于 miss 单价")

        input_ub = raw.get("approved_input_upper_bound")
        if type(input_ub) is not int or input_ub <= WRAPPER_OVERHEAD_TOKENS:
            raise FormalConfigError(
                f"approved_input_upper_bound 必须为大于 {WRAPPER_OVERHEAD_TOKENS} 的整数，当前为 {input_ub!r}"
            )

        tw = raw.get("time_window_beijing")
        if not isinstance(tw, dict):
            raise FormalConfigError("授权文件缺少 time_window_beijing（start_hour / end_hour）")
        sh, eh = tw.get("start_hour"), tw.get("end_hour")
        if type(sh) is not int or type(eh) is not int or not (0 <= sh <= 23 and 0 <= eh <= 23) or sh == eh:
            raise FormalConfigError(f"time_window_beijing 无效：start_hour={sh!r}, end_hour={eh!r}")
        if not _window_hours(sh, eh).issubset(OFFPEAK_BEIJING_HOURS):
            raise FormalConfigError(
                f"time_window_beijing 不得放宽于正式方案限定的北京时间 19:00–次日 08:00 前：当前 {sh}:00–{eh}:00"
            )

        max_calls = raw.get("max_calls")
        if type(max_calls) is not int or max_calls < 1:
            raise FormalConfigError(f"max_calls 必须为正整数，当前为 {max_calls!r}")
        max_cost = parse_decimal(raw.get("max_cost_rmb"), field_name="max_cost_rmb")

        seed = raw.get("execution_seed")
        if type(seed) is not int:
            raise FormalConfigError(f"execution_seed 必须为整数，当前为 {seed!r}")

        resume_id = ""
        if raw.get("resume_authorization_id"):
            resume_id = _reject_placeholder(raw.get("resume_authorization_id"), "resume_authorization_id")
            if resume_id == auth_id:
                raise FormalConfigError("resume_authorization_id 必须独立于初次 authorization_id")

        raw_run_dir = _reject_placeholder(raw.get("run_dir"), "run_dir")
        resolved_run_dir = Path(raw_run_dir).expanduser().resolve()
        if resolved_run_dir == _TRACKED_RESULTS_DIR or resolved_run_dir.is_relative_to(_TRACKED_RESULTS_DIR):
            raise FormalConfigError(f"授权文件绑定的 run_dir 禁止位于可提交结果目录内：{raw_run_dir}")
        bound_run_dir = str(resolved_run_dir)

        return cls(
            authorization_id=auth_id,
            approved_by=approved_by,
            approved_at=approved_at,
            scope=scope,
            include_private=False,
            expected_commit=expected_commit,
            dataset_sha256=dataset_sha,
            expected_n_items=n_items,
            index_digest_v2=index_v2,
            embedding_model=emb_model,
            provider=provider,
            host=host,
            model=model,
            thinking=thinking,
            prompt_sha256=cleaned_prompts,
            miss_rate_per_million=miss_rate,
            hit_rate_per_million=hit_rate,
            output_rate_per_million=out_rate,
            approved_input_upper_bound=input_ub,
            window_start_hour=sh,
            window_end_hour=eh,
            max_calls=max_calls,
            max_cost_rmb=max_cost,
            execution_seed=seed,
            resume_authorization_id=resume_id,
            bound_run_dir=bound_run_dir,
        )

    @classmethod
    def load(cls, path: Path) -> "FormalAuthorization":
        if not path.exists():
            raise FormalConfigError(f"找不到授权文件：{path}")
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise FormalConfigError(f"授权文件 JSON 解析失败：{exc}") from exc
        return cls.from_dict(raw)

    def public_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "authorization_id": self.authorization_id,
            "approved_by": self.approved_by,
            "approved_at": self.approved_at,
            "scope": self.scope,
            "include_private": self.include_private,
            "expected_commit": self.expected_commit,
            "dataset_sha256": self.dataset_sha256,
            "expected_n_items": self.expected_n_items,
            "index_digest_format": INDEX_DIGEST_FORMAT,
            "index_digest_v2": self.index_digest_v2,
            "embedding_model": self.embedding_model,
            "provider": self.provider,
            "host": self.host,
            "model": self.model,
            "thinking": self.thinking,
            "prompt_sha256": dict(self.prompt_sha256),
            "pricing_per_million": {
                "miss": fmt_decimal(self.miss_rate_per_million),
                "hit": fmt_decimal(self.hit_rate_per_million),
                "output": fmt_decimal(self.output_rate_per_million),
            },
            "approved_input_upper_bound": self.approved_input_upper_bound,
            "wrapper_overhead_tokens": WRAPPER_OVERHEAD_TOKENS,
            "wrapper_overhead_note": "engineering_estimate_not_provider_exact_count",
            "time_window_beijing": {
                "start_hour": self.window_start_hour,
                "end_hour": self.window_end_hour,
            },
            "max_calls": self.max_calls,
            "max_cost_rmb": fmt_decimal(self.max_cost_rmb),
            "execution_seed": self.execution_seed,
        }
        if self.bound_run_dir:
            d["run_dir"] = self.bound_run_dir
        return d

    def identity_fingerprint(self) -> str:
        """用于续跑一致性与本机授权唯一性核对的身份摘要（不含单次 resume_authorization_id）。"""
        return canonical_json_sha256(self.public_dict())


class AuthRegistryLock:
    """本机授权唯一性注册与排他锁：保证同一 authorization_id 只能绑定一个运行目录并开启一轮评测。

    防止：
    - 复制授权文件或更换空目录重置预算；
    - 双进程持同一授权并发启动不同运行目录；
    - 反复套用同一个 resume_authorization_id 续跑。

    本地防误用范围说明：本机制基于同机注册目录（默认 out/.formal_auth_registry/，可通过
    FORMAL_AUTH_REGISTRY_DIR 指定）与 fcntl.flock 实现，用于单机防误操作，不替代跨机/账号级配额治理。
    """

    def __init__(
        self,
        auth: FormalAuthorization,
        run_dir: Path,
        *,
        resume: bool = False,
        resume_confirm: str = "",
        registry_dir: Path | None = None,
    ):
        self.auth = auth
        self.run_dir = run_dir.resolve()
        self.resume = bool(resume)
        self.resume_confirm = (resume_confirm or "").strip()
        self.registry_dir = (registry_dir or auth_registry_dir()).resolve()
        self._key = hashlib.sha256(auth.authorization_id.encode("utf-8")).hexdigest()
        self.lock_path = self.registry_dir / f"{self._key}.lock"
        self.record_path = self.registry_dir / f"{self._key}.json"
        self._fd: int | None = None
        self._record: dict[str, Any] | None = None

    def __enter__(self) -> "AuthRegistryLock":
        if not self.auth.bound_run_dir or Path(self.auth.bound_run_dir).resolve() != self.run_dir:
            raise FormalConfigError(
                f"运行目录与授权文件绑定的 run_dir 不一致：授权绑定 {self.auth.bound_run_dir!r}，当前 {self.run_dir}"
            )
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(fd)
            raise FormalLockError(
                f"授权标识 {self.auth.authorization_id} 正在被另一进程使用，禁止双进程并发启动重置预算"
            ) from exc
        os.ftruncate(fd, 0)
        os.write(fd, f"pid={os.getpid()}\nrun_dir={self.run_dir}\n".encode("utf-8"))
        os.fsync(fd)
        self._fd = fd

        try:
            if self.record_path.exists():
                try:
                    rec = json.loads(self.record_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError as exc:
                    raise FormalRecoveryError(f"授权注册记录损坏：{self.record_path.name}") from exc
                if not isinstance(rec, dict):
                    raise FormalRecoveryError(f"授权注册记录格式非法：{self.record_path.name}")
                self._record = rec
                self._verify_existing_record(rec)
            else:
                self._record = None
                if self.resume:
                    raise FormalRecoveryError(
                        f"缺少授权标识 {self.auth.authorization_id} 的本机注册记录（{self.record_path.name}），"
                        "禁止自动补建并拒绝续跑，请先核查本机运行现场"
                    )
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def _verify_existing_record(self, rec: dict[str, Any]) -> None:
        bound = str(Path(rec.get("bound_run_dir", "")).resolve()) if rec.get("bound_run_dir") else ""
        rec_fp = rec.get("auth_fingerprint")
        cur_fp = self.auth.identity_fingerprint()
        if not self.resume:
            if bound and bound != str(self.run_dir):
                raise FormalConfigError(
                    f"授权标识 {self.auth.authorization_id} 已绑定其他运行目录，同一授权禁止换目录或复制授权重开一轮"
                )
            raise FormalRecoveryError(
                f"授权标识 {self.auth.authorization_id} 已在本机开启过正式评测，禁止重复启动；"
                "如需续跑未开始题位，请先 status 核账后使用独立 resume_authorization_id 执行 resume"
            )
        # resume 校验
        if bound != str(self.run_dir):
            raise FormalRecoveryError(
                f"授权标识 {self.auth.authorization_id} 绑定的运行目录与当前目录不符，禁止在副本目录续跑"
            )
        if rec_fp != cur_fp:
            raise FormalRecoveryError(
                f"授权标识 {self.auth.authorization_id} 的授权身份摘要与初次绑定不符，禁止篡改授权后续跑"
            )
        used = list(rec.get("used_resume_ids") or [])
        if self.resume_confirm in used:
            raise FormalRecoveryError(
                f"续跑确认标识 {self.resume_confirm} 已使用过，禁止反复套用同一续跑授权；需负责人另行签署新标识"
            )

    def claim_initial(self, *, ts_utc: str) -> None:
        """首次正式运行通过全部前置核验后，将 authorization_id 永久绑定至唯一运行目录。"""
        if self._record is not None:
            raise FormalRecoveryError(f"授权标识 {self.auth.authorization_id} 已存在绑定记录")
        rec = {
            "format": "formal_auth_binding_v1",
            "authorization_id": self.auth.authorization_id,
            "auth_fingerprint": self.auth.identity_fingerprint(),
            "bound_run_dir": str(self.run_dir),
            "claimed_at_utc": ts_utc,
            "used_resume_ids": [],
        }
        _atomic_write_json(self.record_path, rec)
        self._record = rec

    def consume_resume(self, *, ts_utc: str) -> None:
        """续跑通过全部前置核验后，登记本次 resume_authorization_id 为已消耗（注册记录缺失时拒绝自动补建）。"""
        if self._record is None:
            raise FormalRecoveryError(
                f"缺少授权标识 {self.auth.authorization_id} 的本机注册记录，禁止自动补建并拒绝续跑"
            )
        used = list(self._record.get("used_resume_ids") or [])
        if self.resume_confirm in used:
            raise FormalRecoveryError(f"续跑确认标识 {self.resume_confirm} 已使用过，禁止反复套用")
        used.append(self.resume_confirm)
        rec = dict(self._record)
        rec["used_resume_ids"] = used
        rec["last_resumed_at_utc"] = ts_utc
        _atomic_write_json(self.record_path, rec)
        self._record = rec

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._fd is not None:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            finally:
                os.close(self._fd)
                self._fd = None


def check_auth_registry_conflict(auth: FormalAuthorization, run_dir: Path) -> str | None:
    """只读检查授权是否已绑定其他运行目录（供 preflight 提示/拦截）。"""
    resolved = run_dir.resolve()
    if auth.bound_run_dir and Path(auth.bound_run_dir).resolve() != resolved:
        return f"运行目录与授权绑定的 run_dir 不符（期望 {auth.bound_run_dir}）"
    reg_dir = auth_registry_dir().resolve()
    key = hashlib.sha256(auth.authorization_id.encode("utf-8")).hexdigest()
    rec_path = reg_dir / f"{key}.json"
    if not rec_path.exists():
        return None
    try:
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return "本机授权注册记录损坏"
    bound = str(Path(rec.get("bound_run_dir", "")).resolve()) if rec.get("bound_run_dir") else ""
    if bound and bound != str(resolved):
        return f"授权标识 {auth.authorization_id} 已绑定其他运行目录，禁止换目录重开"
    return None


class RunDirLock:
    """基于 fcntl.flock 的单写入者排他非阻塞锁，防止双进程并发写同一运行目录。"""

    def __init__(self, run_dir: Path):
        self.run_dir = run_dir
        self.lock_path = run_dir / "run.lock"
        self._fd: int | None = None

    def __enter__(self) -> "RunDirLock":
        self.run_dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(fd)
            raise FormalLockError(f"运行目录已被其他写入进程锁定，禁止并发启动：{self.run_dir}") from exc
        os.ftruncate(fd, 0)
        os.write(fd, f"pid={os.getpid()}\n".encode("utf-8"))
        os.fsync(fd)
        self._fd = fd
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._fd is not None:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            finally:
                os.close(self._fd)
                self._fd = None


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    content = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _append_jsonl_fsync(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def _read_jsonl_strict(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for idx, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw_line.strip():
            continue
        try:
            obj = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise FormalRecoveryError(f"账本文件 {path.name} 第 {idx} 行损坏：{exc}") from exc
        if not isinstance(obj, dict):
            raise FormalRecoveryError(f"账本文件 {path.name} 第 {idx} 行不是 JSON 对象")
        out.append(obj)
    return out


def compute_slot_record_sha256(slot_rec: dict[str, Any]) -> str:
    core = {k: v for k, v in slot_rec.items() if k != "slot_record_sha256"}
    return canonical_json_sha256(core)


def compute_completion_seal_sha256(status_doc: dict[str, Any]) -> str:
    core = {k: v for k, v in status_doc.items() if k != "completion_seal_sha256"}
    return canonical_json_sha256(core)


def _validate_timing_dict(timing: Any, *, order_index: int) -> None:
    if not isinstance(timing, dict):
        raise FormalRecoveryError(f"题位序号 {order_index} 的 timing 缺失或非对象")
    for k, v in timing.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) < 0:
            raise FormalRecoveryError(f"题位序号 {order_index} 的 timing.{k} 非法：{v!r}")


@dataclass
class RunInspection:
    """重启/恢复/导出/揭晓共用核账结果。

    注意：summary_dict() 严格仅输出匿名进度、支出、停止原因和状态（不含任何题号、slot_id 或路径）；
    详细 slot_id/path 字段仅保留在内存对象属性中供负责人隔离诊断与内部核账使用。
    """

    status: str
    recoverable: bool
    manifest: dict[str, Any] | None
    pending_by_seq: dict[int, dict[str, Any]]
    settled_by_seq: dict[int, dict[str, Any]]
    completed_slots: dict[str, dict[str, Any]]
    failed_slots: dict[str, dict[str, Any]]
    stops: list[dict[str, Any]]
    resumes: list[dict[str, Any]]
    sessions: list[dict[str, Any]]
    completion_record: dict[str, Any] | None
    unsettled_seqs: list[int]
    half_completed_slots: list[str]
    half_completed_slot_indices: list[int]
    failed_slot_indices: list[int]
    anomaly_seqs: list[int]
    calls_used: int
    call_breakdown: dict[str, int]
    known_cost_rmb: Decimal
    retained_reserve_rmb: Decimal
    issues: list[str]

    @property
    def total_budget_occupied_rmb(self) -> Decimal:
        return self.known_cost_rmb + self.retained_reserve_rmb

    def summary_dict(self) -> dict[str, Any]:
        """严格匿名化的常规进度与支出摘要（不含 item_id / slot_id / path）。"""
        return {
            "status": self.status,
            "recoverable": self.recoverable,
            "calls_used": self.calls_used,
            "call_breakdown": dict(self.call_breakdown),
            "completed_slots": len(self.completed_slots),
            "failed_slots": len(self.failed_slots),
            "total_slots": len((self.manifest or {}).get("schedule") or []),
            "unsettled_seqs": list(self.unsettled_seqs),
            "half_completed_slot_count": len(self.half_completed_slots),
            "half_completed_slot_indices": list(self.half_completed_slot_indices),
            "failed_slot_indices": list(self.failed_slot_indices),
            "anomaly_seqs": list(self.anomaly_seqs),
            "known_cost_rmb": fmt_decimal(self.known_cost_rmb),
            "retained_reserve_rmb": fmt_decimal(self.retained_reserve_rmb),
            "total_budget_occupied_rmb": fmt_decimal(self.total_budget_occupied_rmb),
            "issues": list(self.issues),
        }


def _recompute_and_verify_ledger_entry(
    *,
    seq: int,
    p_rec: dict[str, Any],
    s_rec: dict[str, Any] | None,
    auth_dict: dict[str, Any],
) -> tuple[Decimal, Decimal, bool]:
    """基于 manifest 授权单价与核准上界独立复算单条待结/结算流水，拒绝篡改费用或预留。

    返回 (known_cost_delta, retained_reserve_delta, is_anomaly)。
    """
    pricing = auth_dict["pricing_per_million"]
    miss_rate = parse_decimal(pricing["miss"], field_name="manifest.pricing.miss")
    hit_rate = parse_decimal(pricing["hit"], field_name="manifest.pricing.hit", allow_zero=True)
    out_rate = parse_decimal(pricing["output"], field_name="manifest.pricing.output")
    input_ub = int(auth_dict["approved_input_upper_bound"])
    expected_model = str(auth_dict["model"])

    max_tokens = p_rec.get("max_tokens")
    if type(max_tokens) is not int or max_tokens <= 0:
        raise FormalRecoveryError(f"pending[{seq}] 缺少合法 max_tokens")
    expected_reserve = compute_reservation_rmb(
        approved_input_upper_bound=input_ub,
        max_tokens=max_tokens,
        miss_rate_per_million=miss_rate,
        output_rate_per_million=out_rate,
    )
    recorded_reserve = parse_decimal(p_rec.get("reserve_rmb"), field_name=f"pending[{seq}].reserve_rmb")
    if recorded_reserve != expected_reserve:
        raise FormalRecoveryError(
            f"pending[{seq}] 预留金额被篡改或不一致：记录 {recorded_reserve}，复算 {expected_reserve}"
        )

    if s_rec is None:
        return Decimal("0"), expected_reserve, False

    if s_rec.get("role") != p_rec.get("role"):
        raise FormalRecoveryError(f"req_seq={seq} 待结与结算 role 不一致")
    if p_rec.get("call_kind") and s_rec.get("call_kind") != p_rec.get("call_kind"):
        raise FormalRecoveryError(f"req_seq={seq} 待结与结算 call_kind 不一致")

    outcome = s_rec.get("outcome")
    usage_known = s_rec.get("usage_known") is True
    usage_trusted = s_rec.get("usage_trusted", usage_known) is True

    if outcome == "settled":
        if not usage_known or not usage_trusted:
            raise FormalRecoveryError(f"settled[{seq}] 标为 settled 但用量未可信核验")
        if s_rec.get("served_model") != expected_model:
            raise FormalRecoveryError(f"settled[{seq}] served_model 与授权不符")
        if s_rec.get("finish_reason") not in ALLOWED_FINISH_REASONS:
            raise FormalRecoveryError(f"settled[{seq}] finish_reason 非法：{s_rec.get('finish_reason')!r}")
        pt = s_rec.get("prompt_tokens")
        ct = s_rec.get("completion_tokens")
        if type(pt) is not int or type(ct) is not int or pt < 0 or ct < 0 or pt > input_ub or ct > max_tokens:
            raise FormalRecoveryError(f"settled[{seq}] 用量越界：prompt={pt!r}, completion={ct!r}")
        raw_u = s_rec.get("raw_usage")
        if isinstance(raw_u, dict) and "total_tokens" in raw_u:
            tt = raw_u.get("total_tokens")
            if type(tt) is not int or tt != pt + ct:
                raise FormalRecoveryError(f"settled[{seq}] raw_usage.total_tokens 与分项不符")
        hit_tok = s_rec.get("cache_hit_tokens")
        if s_rec.get("cache_hit_priced_as_miss") is True:
            hit_for_calc = None
        else:
            if type(hit_tok) is not int or not (0 <= hit_tok <= pt):
                raise FormalRecoveryError(f"settled[{seq}] cache_hit_tokens 非法：{hit_tok!r}")
            hit_for_calc = hit_tok
        expected_cost, _ = settle_call_cost_rmb(
            prompt_tokens=pt,
            cache_hit_tokens=hit_for_calc,
            completion_tokens=ct,
            miss_rate_per_million=miss_rate,
            hit_rate_per_million=hit_rate,
            output_rate_per_million=out_rate,
        )
        recorded_cost = parse_decimal(s_rec.get("cost_rmb"), field_name=f"settled[{seq}].cost_rmb", allow_zero=True)
        if recorded_cost != expected_cost:
            raise FormalRecoveryError(
                f"settled[{seq}] 结算金额与原始用量复算不符（可能被篡改）：记录 {recorded_cost}，复算 {expected_cost}"
            )
        recorded_ret = parse_decimal(
            s_rec.get("retained_reserve_rmb"), field_name=f"settled[{seq}].retained_reserve_rmb", allow_zero=True
        )
        if recorded_ret != Decimal("0"):
            raise FormalRecoveryError(f"settled[{seq}] 正常结算不应保留预留额：{recorded_ret}")
        return expected_cost, Decimal("0"), False

    # 异常或错误结算：核验可信结算 vs 未知预留
    if usage_known and usage_trusted and s_rec.get("cost_rmb") is not None:
        pt = s_rec.get("prompt_tokens")
        ct = s_rec.get("completion_tokens")
        if type(pt) is not int or type(ct) is not int or pt < 0 or ct < 0 or pt > input_ub or ct > max_tokens:
            raise FormalRecoveryError(f"settled[{seq}] 异常记录声称可信用量但数值越界")
        hit_for_calc = None if s_rec.get("cache_hit_priced_as_miss") is True else s_rec.get("cache_hit_tokens")
        expected_cost, _ = settle_call_cost_rmb(
            prompt_tokens=pt,
            cache_hit_tokens=hit_for_calc,
            completion_tokens=ct,
            miss_rate_per_million=miss_rate,
            hit_rate_per_million=hit_rate,
            output_rate_per_million=out_rate,
        )
        recorded_cost = parse_decimal(s_rec.get("cost_rmb"), field_name=f"settled[{seq}].cost_rmb", allow_zero=True)
        if recorded_cost != expected_cost:
            raise FormalRecoveryError(f"settled[{seq}] 异常记录可信结算金额与复算不符")
        recorded_ret = parse_decimal(
            s_rec.get("retained_reserve_rmb"), field_name=f"settled[{seq}].retained_reserve_rmb", allow_zero=True
        )
        if recorded_ret != Decimal("0"):
            raise FormalRecoveryError(f"settled[{seq}] 异常记录可信结算的预留额应为 0")
        return expected_cost, Decimal("0"), True

    if s_rec.get("cost_rmb") is not None:
        raise FormalRecoveryError(f"settled[{seq}] 不可信/未知用量记录不得写入 cost_rmb")
    recorded_ret = parse_decimal(
        s_rec.get("retained_reserve_rmb"), field_name=f"settled[{seq}].retained_reserve_rmb", allow_zero=True
    )
    if recorded_ret != expected_reserve:
        raise FormalRecoveryError(
            f"settled[{seq}] 未知/不可信用量的保留预留额与复算不符：记录 {recorded_ret}，复算 {expected_reserve}"
        )
    return Decimal("0"), expected_reserve, True


def inspect_run_dir(
    run_dir: Path,
    *,
    expected_auth: FormalAuthorization | None = None,
    verify_sealed_snapshot: bool = True,
) -> RunInspection:
    """统一核账与完整性校验（run / status / resume / export / reveal 共用）。

    校验项：
    1. manifest 身份指纹、授权与 schedule 完整性；
    2. pending/settled 流水连续序号 1..K、无删行/重复/超额、逐条独立复算预留与结算费用；
    3. slots_completed 与 schedule 顺序一致、零错误、每题位 request_digests 与 pending 严格一一对应
       （仅合法零命中拒答允许 Path A 零请求）、timing 合法且 slot_record_sha256 未篡改；
    4. verify_sealed_snapshot=True（默认，适用于启动前/status/续跑前/导出/揭晓）时，
       无论上次是 completed 还是 stopped，均强制核对 run_status_latest.json 的封签、四份文件 SHA256、
       sealed_counts、sessions 累计完成数与 stops 累计调用数，彻底拦截清空/截断流水导致的进度回退与重复发送；
       verify_sealed_snapshot=False 仅用于单次会话末尾落盘新终态前的当次核算。
    """
    manifest_path = run_dir / "manifest.json"
    pending_path = run_dir / "ledger_pending.jsonl"
    settled_path = run_dir / "ledger_settled.jsonl"
    completed_path = run_dir / "slots_completed.jsonl"
    failed_path = run_dir / "slots_failed.jsonl"
    stops_path = run_dir / "stops.jsonl"
    resumes_path = run_dir / "resumes.jsonl"
    sessions_path = run_dir / "sessions.jsonl"
    status_path = run_dir / "run_status_latest.json"

    has_any = any(
        p.exists()
        for p in (
            manifest_path, pending_path, settled_path, completed_path,
            failed_path, stops_path, resumes_path, sessions_path, status_path,
        )
    )
    empty_breakdown = {k: 0 for k in CALL_KINDS}
    if not has_any:
        return RunInspection(
            status="empty", recoverable=False, manifest=None,
            pending_by_seq={}, settled_by_seq={}, completed_slots={}, failed_slots={},
            stops=[], resumes=[], sessions=[], completion_record=None,
            unsettled_seqs=[], half_completed_slots=[], half_completed_slot_indices=[],
            failed_slot_indices=[], anomaly_seqs=[],
            calls_used=0, call_breakdown=empty_breakdown,
            known_cost_rmb=Decimal("0"), retained_reserve_rmb=Decimal("0"),
            issues=[],
        )

    if not manifest_path.exists():
        raise FormalRecoveryError(f"运行目录存在账本文件但缺少 manifest.json：{run_dir}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise FormalRecoveryError(f"manifest.json 损坏：{exc}") from exc
    if not isinstance(manifest, dict) or not isinstance(manifest.get("schedule"), list) or not isinstance(manifest.get("auth"), dict):
        raise FormalRecoveryError("manifest.json 结构不完整（缺少 auth 或 schedule）")

    auth_dict = manifest["auth"]
    recomputed_fp = canonical_json_sha256(auth_dict)
    if manifest.get("auth_fingerprint") != recomputed_fp:
        raise FormalRecoveryError("manifest.json 的 auth_fingerprint 与 auth 内容不符（可能已篡改）")
    if expected_auth is not None:
        want_fp = expected_auth.identity_fingerprint()
        if manifest.get("auth_fingerprint") != want_fp:
            raise FormalRecoveryError(
                f"运行目录身份与本次授权不一致（manifest={recomputed_fp[:12]}, 当前={want_fp[:12]}），拒绝续跑或覆盖"
            )

    schedule = manifest["schedule"]
    if manifest.get("schedule_sha256") != canonical_json_sha256(schedule):
        raise FormalRecoveryError("manifest.json 的 schedule_sha256 校验失败")
    schedule_ids = [s["slot_id"] for s in schedule]
    schedule_by_id = {s["slot_id"]: s for s in schedule}
    if len(schedule_ids) != len(schedule_by_id):
        raise FormalRecoveryError("manifest.json schedule 包含重复 slot_id")
    if len(schedule_ids) != 2 * int(manifest.get("n_items", -1)):
        raise FormalRecoveryError("manifest.json 的 schedule 长度不等于 2N")

    pending_rows = _read_jsonl_strict(pending_path)
    settled_rows = _read_jsonl_strict(settled_path)
    completed_rows = _read_jsonl_strict(completed_path)
    failed_rows = _read_jsonl_strict(failed_path)
    stops = _read_jsonl_strict(stops_path)
    resumes = _read_jsonl_strict(resumes_path)
    sessions = _read_jsonl_strict(sessions_path)

    pending_by_seq: dict[int, dict[str, Any]] = {}
    pending_by_slot: dict[str, list[dict[str, Any]]] = {}
    call_counter: Counter[str] = Counter()
    for idx, rec in enumerate(pending_rows, 1):
        seq = rec.get("req_seq")
        if type(seq) is not int or seq != idx or seq in pending_by_seq:
            raise FormalRecoveryError(
                f"ledger_pending.jsonl 请求序号不连续或重复（期望 {idx}，实际 {seq!r}；可能存在删行或篡改）"
            )
        sid = rec.get("slot_id")
        if sid not in schedule_by_id:
            raise FormalRecoveryError(f"ledger_pending.jsonl 含未知题位（req_seq={seq}）")
        sched_entry = schedule_by_id[sid]
        if rec.get("item_id") != sched_entry["item_id"] or rec.get("path") != sched_entry["path"]:
            raise FormalRecoveryError(f"ledger_pending.jsonl req_seq={seq} 的题位与路径信息错配")
        ck = rec.get("call_kind")
        if ck is not None and ck not in CALL_KINDS_SET:
            raise FormalRecoveryError(f"ledger_pending.jsonl req_seq={seq} 含非法 call_kind：{ck!r}")
        if ck:
            call_counter[ck] += 1
        pending_by_seq[seq] = rec
        pending_by_slot.setdefault(sid, []).append(rec)

    max_calls = int(auth_dict["max_calls"])
    if len(pending_by_seq) > max_calls:
        raise FormalRecoveryError(
            f"ledger_pending.jsonl 请求数（{len(pending_by_seq)}）超过授权上限 max_calls={max_calls}"
        )

    settled_by_seq: dict[int, dict[str, Any]] = {}
    for rec in settled_rows:
        seq = rec.get("req_seq")
        if type(seq) is not int or seq not in pending_by_seq:
            raise FormalRecoveryError(f"ledger_settled.jsonl 出现无对应待结记录的 req_seq：{seq!r}")
        if seq in settled_by_seq:
            raise FormalRecoveryError(f"ledger_settled.jsonl 出现重复结算 req_seq：{seq!r}")
        p_rec = pending_by_seq[seq]
        if rec.get("slot_id") != p_rec.get("slot_id") or rec.get("item_id") != p_rec.get("item_id") or rec.get("path") != p_rec.get("path"):
            raise FormalRecoveryError(f"req_seq={seq} 的待结与结算题位信息不一致")
        settled_by_seq[seq] = rec

    unsettled_seqs = sorted(set(pending_by_seq) - set(settled_by_seq))
    anomaly_seqs: list[int] = []
    known_cost = Decimal("0")
    retained_reserve = Decimal("0")

    for seq in range(1, len(pending_by_seq) + 1):
        p_rec = pending_by_seq[seq]
        s_rec = settled_by_seq.get(seq)
        kc_delta, rr_delta, is_anom = _recompute_and_verify_ledger_entry(
            seq=seq, p_rec=p_rec, s_rec=s_rec, auth_dict=auth_dict,
        )
        known_cost += kc_delta
        retained_reserve += rr_delta
        if is_anom:
            anomaly_seqs.append(seq)

    max_cost = parse_decimal(auth_dict["max_cost_rmb"], field_name="manifest.auth.max_cost_rmb")
    has_budget_exceeded_stop = any(st.get("reason") == "settled_cost_exceeded_budget" for st in stops)
    if known_cost + retained_reserve > max_cost and not has_budget_exceeded_stop:
        raise FormalRecoveryError(
            f"账本累计占用（{fmt_decimal(known_cost + retained_reserve)}）超过授权上限 {fmt_decimal(max_cost)}"
        )

    completed_slots: dict[str, dict[str, Any]] = {}
    for pos, rec in enumerate(completed_rows):
        sid = rec.get("slot_id")
        if sid not in schedule_by_id:
            raise FormalRecoveryError(f"slots_completed.jsonl 第 {pos + 1} 行含未知题位")
        if sid in completed_slots:
            raise FormalRecoveryError(f"slots_completed.jsonl 第 {pos + 1} 行存在重复完成题位")
        sched_entry = schedule_by_id[sid]
        if sid != schedule_ids[pos]:
            raise FormalRecoveryError(
                f"slots_completed.jsonl 题位顺序与 schedule 不一致（位置 {pos}）"
            )
        if (
            rec.get("order_index") != sched_entry["order_index"]
            or rec.get("item_id") != sched_entry["item_id"]
            or rec.get("path") != sched_entry["path"]
            or rec.get("as_of") != sched_entry["as_of"]
        ):
            raise FormalRecoveryError(f"slots_completed.jsonl 位置 {pos} 的元数据与 schedule 不一致")
        if rec.get("error"):
            raise FormalRecoveryError(f"slots_completed.jsonl 位置 {pos} 含执行错误，错误题位不得记为完成")
        if rec.get("found") is True and not str(rec.get("answer") or "").strip():
            raise FormalRecoveryError(f"slots_completed.jsonl 位置 {pos} found=True 但回答正文为空")
        if "slot_record_sha256" in rec:
            if compute_slot_record_sha256(rec) != rec.get("slot_record_sha256"):
                raise FormalRecoveryError(f"slots_completed.jsonl 位置 {pos} 内容摘要校验失败（可能已篡改）")
        _validate_timing_dict(rec.get("timing"), order_index=pos)

        # 核对每题位与 pending/settled 账本请求一一对应（防止删除请求流水）
        req_digests = rec.get("request_digests")
        if not isinstance(req_digests, list):
            raise FormalRecoveryError(f"slots_completed.jsonl 位置 {pos} 缺少 request_digests 列表")
        slot_pending = pending_by_slot.get(sid, [])
        if len(req_digests) != len(slot_pending):
            raise FormalRecoveryError(
                f"slots_completed.jsonl 位置 {pos} 记录的请求数（{len(req_digests)}）与请求流水（{len(slot_pending)}）不符"
            )
        if rec.get("llm_calls") != len(slot_pending):
            raise FormalRecoveryError(
                f"slots_completed.jsonl 位置 {pos} 的 llm_calls（{rec.get('llm_calls')}）与请求流水（{len(slot_pending)}）不符"
            )
        for d_rec, p_rec in zip(req_digests, slot_pending):
            if (
                d_rec.get("req_seq") != p_rec.get("req_seq")
                or d_rec.get("request_sha256") != p_rec.get("request_sha256")
                or d_rec.get("role") != p_rec.get("role")
            ):
                raise FormalRecoveryError(f"slots_completed.jsonl 位置 {pos} 的请求摘要与流水不匹配")
            if p_rec["req_seq"] not in settled_by_seq or settled_by_seq[p_rec["req_seq"]].get("outcome") != "settled":
                raise FormalRecoveryError(f"slots_completed.jsonl 位置 {pos} 存在未正常结算的请求")

        # 合法零请求仅允许 Path A 在检索零命中时正常拒答
        if len(slot_pending) == 0:
            first_hits = rec.get("first_hits_meta")
            legal_zero_refusal = (
                rec.get("path") == "A"
                and rec.get("found") is False
                and isinstance(first_hits, list)
                and len(first_hits) == 0
                and not rec.get("error")
            )
            if not legal_zero_refusal:
                raise FormalRecoveryError(
                    f"slots_completed.jsonl 位置 {pos} 仅有 0 条请求流水且不属于合法零命中拒答"
                )
        completed_slots[sid] = rec

    failed_slots: dict[str, dict[str, Any]] = {}
    for pos, rec in enumerate(failed_rows):
        sid = rec.get("slot_id")
        if sid not in schedule_by_id:
            raise FormalRecoveryError(f"slots_failed.jsonl 第 {pos + 1} 行含未知题位")
        if sid in completed_slots:
            raise FormalRecoveryError(f"题位同时出现在已完成与失败记录中（序号 {schedule_by_id[sid]['order_index']}）")
        failed_slots[sid] = rec

    touched_slots = set(pending_by_slot.keys())
    half_completed_slots = [
        sid for sid in schedule_ids
        if sid in touched_slots and sid not in completed_slots and sid not in failed_slots
    ]
    half_completed_indices = [schedule_by_id[sid]["order_index"] for sid in half_completed_slots]
    failed_indices = [schedule_by_id[sid]["order_index"] for sid in schedule_ids if sid in failed_slots]

    completion_record: dict[str, Any] | None = None
    if status_path.exists():
        try:
            completion_record = json.loads(status_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise FormalRecoveryError(f"run_status_latest.json 损坏：{exc}") from exc
        if not isinstance(completion_record, dict):
            raise FormalRecoveryError("run_status_latest.json 不是 JSON 对象")

    # 静态核账（启动前 / status / 续跑前 / 导出 / 揭晓）：先核对会话进度、停止累计与上次封签快照，防止截断流水回退进度
    if verify_sealed_snapshot:
        sessions_completed_total = 0
        for s_idx, s_rec in enumerate(sessions, 1):
            nc = s_rec.get("newly_completed_slots")
            if type(nc) is not int or nc < 0:
                raise FormalRecoveryError(f"sessions.jsonl 第 {s_idx} 行 newly_completed_slots 非法：{nc!r}")
            sessions_completed_total += nc
        if sessions and sessions_completed_total != len(completed_slots):
            raise FormalRecoveryError(
                f"运行进度回退或记录不一致：sessions.jsonl 累计完成 {sessions_completed_total} 题位，"
                f"但 slots_completed.jsonl 仅有 {len(completed_slots)} 题位，拒绝恢复或发布"
            )
        for st_idx, st_rec in enumerate(stops, 1):
            st_calls = st_rec.get("calls_used")
            if type(st_calls) is int and st_calls > len(pending_by_seq):
                raise FormalRecoveryError(
                    f"请求账本回退：stops.jsonl 第 {st_idx} 行记录已用 {st_calls} 次，"
                    f"但 ledger_pending.jsonl 仅有 {len(pending_by_seq)} 条，拒绝恢复或发布"
                )
        if completion_record is not None:
            _verify_snapshot_files_and_counts(
                run_dir=run_dir,
                manifest=manifest,
                completion_record=completion_record,
                n_pending=len(pending_by_seq),
                n_settled=len(settled_by_seq),
                n_completed=len(completed_slots),
                n_failed=len(failed_slots),
                n_sessions=len(sessions),
                known_cost=known_cost,
                retained_reserve=retained_reserve,
            )

    issues: list[str] = []
    if unsettled_seqs:
        issues.append(f"存在未结请求 req_seq={unsettled_seqs}（发出后未结算即中断），需人工核对账单，禁止自动重发")
    if failed_indices:
        issues.append(f"存在 {len(failed_indices)} 个执行失败题位（进度序号 {failed_indices}），需人工排查，禁止发布完整成绩")
    if half_completed_indices:
        issues.append(f"存在 {len(half_completed_indices)} 个半完成题位（进度序号 {half_completed_indices}），禁止从首轮静默重放")
    if anomaly_seqs:
        issues.append(f"存在异常/待核请求 req_seq={anomaly_seqs}，需人工核对后处理")
    if has_budget_exceeded_stop:
        issues.append("结算累计金额超过预算上限并已止损，需人工核对")

    # 判定状态；声称全部完成（2N 题位齐备）时必须通过可验证的完成封签与前后索引摘要复核
    if unsettled_seqs:
        status, recoverable = "unsettled_pending_requests", False
    elif failed_slots:
        status, recoverable = "failed_slot", False
    elif half_completed_slots:
        status, recoverable = "half_completed_slot", False
    elif anomaly_seqs or has_budget_exceeded_stop:
        status, recoverable = "unresolved_anomaly", False
    elif len(completed_slots) == len(schedule_ids):
        if not verify_sealed_snapshot:
            status, recoverable = "pre_seal_completed", False
        else:
            seal_err = _verify_completion_seal(
                run_dir=run_dir,
                manifest=manifest,
                completion_record=completion_record,
                n_pending=len(pending_by_seq),
                n_settled=len(settled_by_seq),
                n_completed=len(completed_slots),
                n_failed=len(failed_slots),
                n_sessions=len(sessions),
                known_cost=known_cost,
                retained_reserve=retained_reserve,
            )
            if seal_err is not None:
                issues.append(seal_err)
                status, recoverable = "completion_unverified", False
            else:
                status, recoverable = "completed", False
    else:
        # 尚未完成 2N：必须有经核验的上次停止快照、前后索引一致且最后停止原因为可恢复态，才允许 clean_resumable
        if verify_sealed_snapshot and completion_record is None:
            issues.append("缺少上次运行的封签状态文件 run_status_latest.json，无法证明现场完整，禁止自动续跑")
            status, recoverable = "missing_status_snapshot", False
        elif completion_record is not None and completion_record.get("status") == "completed":
            issues.append("运行终态记录为 completed 但已完成题位不足 2N，禁止续跑")
            status, recoverable = "completion_unverified", False
        elif completion_record is not None and completion_record.get("index_unchanged") is False:
            issues.append("运行前后公开索引 v2 摘要不一致，禁止自动续跑或发布")
            status, recoverable = "index_changed", False
        elif any(st.get("reason") == "post_index_digest_mismatch" for st in stops):
            issues.append("历史停止记录显示前后索引摘要不符，禁止自动续跑")
            status, recoverable = "index_changed", False
        elif verify_sealed_snapshot and stops and stops[-1].get("recoverable") is not True:
            issues.append(f"上次停止原因（{stops[-1].get('reason')}）标为不可自动恢复，需人工核对")
            status, recoverable = "non_recoverable_stop", False
        else:
            status, recoverable = "clean_resumable", True

    breakdown = {k: int(call_counter.get(k, 0)) for k in CALL_KINDS}
    return RunInspection(
        status=status,
        recoverable=recoverable,
        manifest=manifest,
        pending_by_seq=pending_by_seq,
        settled_by_seq=settled_by_seq,
        completed_slots=completed_slots,
        failed_slots=failed_slots,
        stops=stops,
        resumes=resumes,
        sessions=sessions,
        completion_record=completion_record,
        unsettled_seqs=unsettled_seqs,
        half_completed_slots=half_completed_slots,
        half_completed_slot_indices=half_completed_indices,
        failed_slot_indices=failed_indices,
        anomaly_seqs=anomaly_seqs,
        calls_used=len(pending_by_seq),
        call_breakdown=breakdown,
        known_cost_rmb=known_cost,
        retained_reserve_rmb=retained_reserve,
        issues=issues,
    )


def _verify_snapshot_files_and_counts(
    *,
    run_dir: Path,
    manifest: dict[str, Any],
    completion_record: dict[str, Any],
    n_pending: int,
    n_settled: int,
    n_completed: int,
    n_failed: int,
    n_sessions: int,
    known_cost: Decimal,
    retained_reserve: Decimal,
) -> None:
    """统一核对 run_status_latest.json 封签、四份核心文件字节 SHA256、累计计数与会话数（适用于停止态与完成态）。"""
    seal = completion_record.get("completion_seal_sha256")
    if not isinstance(seal, str) or compute_completion_seal_sha256(completion_record) != seal:
        raise FormalRecoveryError("run_status_latest.json 封签 completion_seal_sha256 校验失败（可能已篡改）")
    if completion_record.get("auth_fingerprint") != manifest.get("auth_fingerprint"):
        raise FormalRecoveryError("run_status_latest.json 的 auth_fingerprint 与 manifest.json 不符")
    file_hashes = completion_record.get("file_sha256")
    if not isinstance(file_hashes, dict):
        raise FormalRecoveryError("run_status_latest.json 缺少 file_sha256 完整性绑定")
    expected_files = {
        "manifest.json": file_sha256_bytes(run_dir / "manifest.json"),
        "ledger_pending.jsonl": file_sha256_bytes(run_dir / "ledger_pending.jsonl"),
        "ledger_settled.jsonl": file_sha256_bytes(run_dir / "ledger_settled.jsonl"),
        "slots_completed.jsonl": file_sha256_bytes(run_dir / "slots_completed.jsonl"),
    }
    for fname, actual_sha in expected_files.items():
        if file_hashes.get(fname) != actual_sha:
            raise FormalRecoveryError(
                f"运行快照完整性校验失败：{fname} 内容与上次状态封签不一致（可能存在进度回退、删行或篡改）"
            )
    counts = completion_record.get("sealed_counts") or {}
    if (
        counts.get("n_pending") != n_pending
        or counts.get("n_settled") != n_settled
        or counts.get("n_completed_slots") != n_completed
        or counts.get("n_failed_slots") != n_failed
        or counts.get("known_cost_rmb") != fmt_decimal(known_cost)
        or counts.get("retained_reserve_rmb") != fmt_decimal(retained_reserve)
    ):
        raise FormalRecoveryError("run_status_latest.json 封签计数/金额与当前账本复算不一致")
    if completion_record.get("sessions_count") != n_sessions:
        raise FormalRecoveryError(
            f"run_status_latest.json 记录的会话数（{completion_record.get('sessions_count')}）"
            f"与 sessions.jsonl（{n_sessions}）不一致"
        )


def _verify_completion_seal(
    *,
    run_dir: Path,
    manifest: dict[str, Any],
    completion_record: dict[str, Any] | None,
    n_pending: int,
    n_settled: int,
    n_completed: int,
    n_failed: int,
    n_sessions: int,
    known_cost: Decimal,
    retained_reserve: Decimal,
) -> str | None:
    """校验 2N 全部完成后的权威终态文件 run_status_latest.json（复用统一快照核对，并验证完成态与前后索引一致）。"""
    if completion_record is None:
        return "缺少权威运行终态文件 run_status_latest.json，无法确认完成与前后索引核对"
    _verify_snapshot_files_and_counts(
        run_dir=run_dir,
        manifest=manifest,
        completion_record=completion_record,
        n_pending=n_pending,
        n_settled=n_settled,
        n_completed=n_completed,
        n_failed=n_failed,
        n_sessions=n_sessions,
        known_cost=known_cost,
        retained_reserve=retained_reserve,
    )
    if completion_record.get("status") != "completed":
        return f"运行终态文件记录状态为 {completion_record.get('status')!r}（非 completed），原因：{completion_record.get('stopped_reason')!r}"
    if completion_record.get("stopped_reason") is not None:
        return f"运行终态文件记录存在停止原因：{completion_record.get('stopped_reason')!r}"
    if completion_record.get("index_unchanged") is not True:
        return "运行前后公开索引 v2 摘要不一致（index_unchanged != true），禁止作为完成批次发布"

    expected_idx = manifest["auth"]["index_digest_v2"]
    if (
        completion_record.get("pre_index_digest") != expected_idx
        or completion_record.get("post_index_digest") != expected_idx
        or manifest.get("pre_index_digest") != expected_idx
    ):
        return "运行前后索引 v2 摘要与授权基准不符，禁止发布"
    return None


class FormalLedger:
    """运行目录持久化句柄：分开记录 manifest、pending、settled、completed、failed、stops、resumes 与 sessions，全部刷盘落盘。"""

    def __init__(self, run_dir: Path, *, write_hook: Callable[[str, dict[str, Any]], None] | None = None):
        self.run_dir = run_dir
        self.manifest_path = run_dir / "manifest.json"
        self.pending_path = run_dir / "ledger_pending.jsonl"
        self.settled_path = run_dir / "ledger_settled.jsonl"
        self.completed_path = run_dir / "slots_completed.jsonl"
        self.failed_path = run_dir / "slots_failed.jsonl"
        self.stops_path = run_dir / "stops.jsonl"
        self.resumes_path = run_dir / "resumes.jsonl"
        self.sessions_path = run_dir / "sessions.jsonl"
        self._write_hook = write_hook

    def write_manifest(self, manifest: dict[str, Any]) -> None:
        if self._write_hook is not None:
            self._write_hook("manifest", manifest)
        _atomic_write_json(self.manifest_path, manifest)

    def append_pending(self, rec: dict[str, Any]) -> None:
        if self._write_hook is not None:
            self._write_hook("pending", rec)
        _append_jsonl_fsync(self.pending_path, rec)

    def append_settled(self, rec: dict[str, Any]) -> None:
        if self._write_hook is not None:
            self._write_hook("settled", rec)
        _append_jsonl_fsync(self.settled_path, rec)

    def append_completed(self, rec: dict[str, Any]) -> None:
        if self._write_hook is not None:
            self._write_hook("completed", rec)
        _append_jsonl_fsync(self.completed_path, rec)

    def append_failed(self, rec: dict[str, Any]) -> None:
        if self._write_hook is not None:
            self._write_hook("failed", rec)
        _append_jsonl_fsync(self.failed_path, rec)

    def append_stop(self, rec: dict[str, Any]) -> None:
        if self._write_hook is not None:
            self._write_hook("stop", rec)
        _append_jsonl_fsync(self.stops_path, rec)

    def append_resume(self, rec: dict[str, Any]) -> None:
        if self._write_hook is not None:
            self._write_hook("resume", rec)
        _append_jsonl_fsync(self.resumes_path, rec)

    def append_session(self, rec: dict[str, Any]) -> None:
        if self._write_hook is not None:
            self._write_hook("session", rec)
        _append_jsonl_fsync(self.sessions_path, rec)

    def write_status_atomic(self, doc: dict[str, Any]) -> None:
        if self._write_hook is not None:
            self._write_hook("status", doc)
        _atomic_write_json(self.run_dir / "run_status_latest.json", doc)

    def write_owner_diagnostics(self, doc: dict[str, Any]) -> None:
        _atomic_write_json(self.run_dir / "owner_diagnostics" / "run_diagnostics_owner_only.json", doc)


class FormalRequestGuard:
    """接入 app.llm.chat_json 发送边界的正式执行保护器（A/C 共用预算、逐次预留与协议/用量核查）。"""

    def __init__(
        self,
        auth: FormalAuthorization,
        ledger: FormalLedger,
        *,
        initial_calls_used: int = 0,
        initial_known_cost_rmb: Decimal = Decimal("0"),
        initial_retained_reserve_rmb: Decimal = Decimal("0"),
        clock: Callable[[], datetime] | None = None,
    ):
        self.auth = auth
        self.ledger = ledger
        self.calls_used = int(initial_calls_used)
        self.known_cost_rmb = Decimal(initial_known_cost_rmb)
        self.retained_reserve_rmb = Decimal(initial_retained_reserve_rmb)
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._current_slot: dict[str, Any] = {}
        self._current_slot_digests: list[dict[str, Any]] = []
        self._stopped_reason: str | None = None

    def set_current_slot(self, *, slot_id: str, item_id: str, path: str, order_index: int = 0) -> None:
        self._current_slot = {"slot_id": slot_id, "item_id": item_id, "path": path, "order_index": order_index}
        self._current_slot_digests = []

    def pop_current_slot_digests(self) -> list[dict[str, Any]]:
        out = list(self._current_slot_digests)
        self._current_slot_digests = []
        return out

    def _now_iso(self) -> str:
        return self._clock().astimezone(timezone.utc).isoformat(timespec="seconds")

    def _record_stop_best_effort(self, reason: str, *, req_seq: int | None, recoverable: bool, detail: dict[str, Any]) -> None:
        self._stopped_reason = reason
        rec = {
            "ts_utc": self._now_iso(),
            "reason": reason,
            "order_index": self._current_slot.get("order_index"),
            "slot_id": self._current_slot.get("slot_id"),
            "item_id": self._current_slot.get("item_id"),
            "path": self._current_slot.get("path"),
            "req_seq": req_seq,
            "calls_used": self.calls_used,
            "known_cost_rmb": fmt_decimal(self.known_cost_rmb),
            "retained_reserve_rmb": fmt_decimal(self.retained_reserve_rmb),
            "recoverable": recoverable,
            "detail": detail,
        }
        try:
            self.ledger.append_stop(rec)
        except OSError:
            pass

    def _stop(self, reason: str, *, req_seq: int | None = None, recoverable: bool = False, detail: dict[str, Any] | None = None) -> None:
        d = dict(detail or {})
        self._record_stop_best_effort(reason, req_seq=req_seq, recoverable=recoverable, detail=d)
        raise LLMGuardStop(reason, d)

    def before_send(self, *, cfg: RoleConfig, url: str, body: dict[str, Any], private: bool) -> dict[str, Any]:
        """在真实请求构造完成、httpx.post 发送前执行全量核验与先记待结流水。"""
        if self._stopped_reason is not None:
            raise LLMGuardStop(f"guard_already_stopped:{self._stopped_reason}")

        if private:
            self._stop("private_content_forbidden", detail={"role": cfg.role})

        parsed = urlparse(url)
        expected_url = f"https://{self.auth.host}/chat/completions"
        if parsed.scheme != "https" or parsed.hostname != self.auth.host or url != expected_url:
            self._stop("unauthorized_endpoint", detail={"url": url, "expected": expected_url})

        if cfg.provider != self.auth.provider or cfg.model != self.auth.model or cfg.thinking != self.auth.thinking:
            self._stop("model_config_mismatch", detail={
                "role": cfg.role,
                "got": {"provider": cfg.provider, "model": cfg.model, "thinking": cfg.thinking},
                "expected": {"provider": self.auth.provider, "model": self.auth.model, "thinking": self.auth.thinking},
            })

        unknown_keys = set(body.keys()) - ALLOWED_REQUEST_BODY_KEYS
        if unknown_keys:
            self._stop("unexpected_request_body_keys", detail={"unknown_keys": sorted(unknown_keys)})
        if body.get("model") != self.auth.model:
            self._stop("request_body_model_mismatch", detail={"body_model": body.get("model")})
        if body.get("response_format") != {"type": "json_object"}:
            self._stop("invalid_response_format", detail={"response_format": body.get("response_format")})
        temp = body.get("temperature")
        if temp not in ALLOWED_TEMPERATURES:
            self._stop("invalid_temperature", detail={"temperature": temp})

        max_tokens = body.get("max_tokens")
        if cfg.role == "rewrite":
            if type(max_tokens) is not int or max_tokens not in ALLOWED_REWRITE_MAX_TOKENS:
                self._stop("invalid_rewrite_max_tokens", detail={"max_tokens": max_tokens})
        elif cfg.role == "answer":
            if type(max_tokens) is not int or max_tokens not in ALLOWED_ANSWER_MAX_TOKENS:
                self._stop("invalid_answer_max_tokens", detail={"max_tokens": max_tokens})
        else:
            self._stop("forbidden_role_in_formal_eval", detail={"role": cfg.role})

        # 强制检查北京时间窗口（双重约束：正式草案 19:00–次日 08:00 前 且 满足授权窗口）
        now_utc = self._clock()
        if (
            not is_within_beijing_window(now_utc, FORMAL_BEIJING_WINDOW_START_HOUR, FORMAL_BEIJING_WINDOW_END_HOUR)
            or not is_within_beijing_window(now_utc, self.auth.window_start_hour, self.auth.window_end_hour)
        ):
            bj_str = now_utc.astimezone(BEIJING).isoformat(timespec="seconds")
            self._stop("outside_beijing_time_window", recoverable=(len(self._current_slot_digests) == 0), detail={
                "beijing_time": bj_str,
                "window": [self.auth.window_start_hour, self.auth.window_end_hour],
                "policy_window": [FORMAL_BEIJING_WINDOW_START_HOUR, FORMAL_BEIJING_WINDOW_END_HOUR],
            })

        # 检查保守输入上界（消息结构不可界定时立即停发）
        try:
            est_input_upper = estimate_input_upper_bound(body.get("messages") or [])
        except LLMGuardStop as ub_exc:
            self._stop(ub_exc.reason, detail=ub_exc.detail)
        if est_input_upper > self.auth.approved_input_upper_bound:
            self._stop("input_upper_bound_exceeded", detail={
                "est_input_upper": est_input_upper,
                "approved_input_upper_bound": self.auth.approved_input_upper_bound,
            })

        # 精确 Decimal 预留金额
        reserve_rmb = compute_reservation_rmb(
            approved_input_upper_bound=self.auth.approved_input_upper_bound,
            max_tokens=max_tokens,
            miss_rate_per_million=self.auth.miss_rate_per_million,
            output_rate_per_million=self.auth.output_rate_per_million,
        )

        # 校验共享 A/C 次数上限
        if self.calls_used + 1 > self.auth.max_calls:
            self._stop(
                f"max_calls_reached:{self.calls_used}/{self.auth.max_calls}",
                recoverable=(len(self._current_slot_digests) == 0),
                detail={"calls_used": self.calls_used, "max_calls": self.auth.max_calls},
            )

        # 校验共享 A/C 金额预留上限（精确 Decimal 比较：恰好相等允许，差最小计价单位即停）
        projected = self.known_cost_rmb + self.retained_reserve_rmb + reserve_rmb
        if projected > self.auth.max_cost_rmb:
            self._stop(
                f"max_cost_reserve_exceeded:{fmt_decimal(self.known_cost_rmb + self.retained_reserve_rmb)}"
                f"+{fmt_decimal(reserve_rmb)}>{fmt_decimal(self.auth.max_cost_rmb)}",
                recoverable=(len(self._current_slot_digests) == 0),
                detail={
                    "known_cost_rmb": fmt_decimal(self.known_cost_rmb),
                    "retained_reserve_rmb": fmt_decimal(self.retained_reserve_rmb),
                    "next_reserve_rmb": fmt_decimal(reserve_rmb),
                    "max_cost_rmb": fmt_decimal(self.auth.max_cost_rmb),
                },
            )

        req_seq = self.calls_used + 1
        req_sha = canonical_json_sha256(body)
        call_kind = classify_request_call_kind(
            role=cfg.role,
            body=body,
            prior_slot_digests=self._current_slot_digests,
        )
        stage = call_kind
        pending_rec = {
            "req_seq": req_seq,
            "slot_id": self._current_slot.get("slot_id"),
            "item_id": self._current_slot.get("item_id"),
            "path": self._current_slot.get("path"),
            "role": cfg.role,
            "call_kind": call_kind,
            "stage": stage,
            "request_sha256": req_sha,
            "url": url,
            "request_model": cfg.model,
            "max_tokens": max_tokens,
            "temperature": temp,
            "est_input_upper": est_input_upper,
            "approved_input_upper_bound": self.auth.approved_input_upper_bound,
            "reserve_rmb": fmt_decimal(reserve_rmb),
            "ts_utc": self._now_iso(),
            "status": "pending",
        }
        try:
            self.ledger.append_pending(pending_rec)
        except OSError as exc:
            # 待结流水写盘失败 -> 绝对不发 HTTP 请求！
            self._stop("ledger_pending_write_failed", detail={"error": f"{type(exc).__name__}: {exc}"})

        self.calls_used = req_seq
        self._current_slot_digests.append({
            "req_seq": req_seq,
            "role": cfg.role,
            "call_kind": call_kind,
            "stage": stage,
            "max_tokens": max_tokens,
            "temperature": temp,
            "request_sha256": req_sha,
        })
        return {
            "req_seq": req_seq,
            "role": cfg.role,
            "call_kind": call_kind,
            "stage": stage,
            "max_tokens": max_tokens,
            "reserve_rmb": reserve_rmb,
            "request_sha256": req_sha,
            "request_model": cfg.model,
        }

    def on_error(self, token: dict[str, Any], *, exc: Exception, entry: dict[str, Any]) -> None:
        """超时、断连、HTTP 报错或协议解析失败：保留次数与预留金额，写结算异常记录并立即停止整轮。"""
        req_seq = token["req_seq"]
        reserve_rmb: Decimal = token["reserve_rmb"]
        self.retained_reserve_rmb += reserve_rmb
        settled_rec = {
            "req_seq": req_seq,
            "slot_id": self._current_slot.get("slot_id"),
            "item_id": self._current_slot.get("item_id"),
            "path": self._current_slot.get("path"),
            "role": token["role"],
            "call_kind": token["call_kind"],
            "stage": token["stage"],
            "outcome": "error",
            "served_model": None,
            "prompt_tokens": None,
            "cache_hit_tokens": None,
            "cache_hit_priced_as_miss": False,
            "completion_tokens": None,
            "reasoning_tokens": None,
            "raw_usage": None,
            "cost_rmb": None,
            "retained_reserve_rmb": fmt_decimal(reserve_rmb),
            "usage_known": False,
            "usage_trusted": False,
            "error_code": type(exc).__name__,
            "anomaly_reason": "transport_or_protocol_error",
            "finish_reason": None,
            "ts_utc": self._now_iso(),
        }
        try:
            self.ledger.append_settled(settled_rec)
        except OSError as wexc:
            self._stop("ledger_settled_write_failed", req_seq=req_seq, detail={"error": str(wexc)})
        self._stop(
            f"request_error:{type(exc).__name__}",
            req_seq=req_seq,
            detail={"error_code": type(exc).__name__, "retained_reserve_rmb": fmt_decimal(reserve_rmb)},
        )

    def after_receive(
        self,
        token: dict[str, Any],
        *,
        data_body: dict[str, Any],
        entry: dict[str, Any],
        finish_reason: Any,
    ) -> None:
        """HTTP 200 返回后严格核对协议、返回模型、finish_reason、用量上下界及分项一致性。

        - 任何异常均保留 raw_usage 与待核状态，区分可信结算与未知预留，并立即抛 LLMGuardStop 停止下一请求；
        - 仅完全通过核账且符合原格式重试条件的响应可进入内置格式重试（每次重试重新预留）。
        """
        req_seq = token["req_seq"]
        reserve_rmb: Decimal = token["reserve_rmb"]
        req_max_tokens: int = int(token["max_tokens"])

        anomaly_reasons: list[str] = []
        usage_anomalies: list[str] = []

        # 1) 协议结构核查
        choices = data_body.get("choices") if isinstance(data_body, dict) else None
        if not isinstance(data_body, dict) or not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            anomaly_reasons.append("invalid_response_protocol")
        else:
            msg = choices[0].get("message")
            if not isinstance(msg, dict):
                anomaly_reasons.append("invalid_response_message")
            else:
                msg_content = msg.get("content")
                if msg_content is not None and not isinstance(msg_content, str):
                    anomaly_reasons.append("invalid_message_content_type")

        # 2) 返回模型名核查
        raw_model = data_body.get("model") if isinstance(data_body, dict) else None
        served_model = raw_model.strip() if isinstance(raw_model, str) and raw_model.strip() else None
        model_ok = served_model == self.auth.model
        if served_model is None:
            anomaly_reasons.append("missing_served_model")
        elif not model_ok:
            anomaly_reasons.append(f"served_model_mismatch:{served_model}")

        # 3) finish_reason 核查（仅允许 stop / length）
        finish_str = finish_reason if isinstance(finish_reason, str) else None
        if finish_str not in ALLOWED_FINISH_REASONS:
            anomaly_reasons.append(f"unexpected_finish_reason:{finish_reason!r}")

        # 4) 用量字段、上下界与分项一致性核查
        raw_usage = data_body.get("usage") if isinstance(data_body, dict) else None
        raw_usage_copy = dict(raw_usage) if isinstance(raw_usage, dict) else None
        prompt_tok = raw_usage.get("prompt_tokens") if isinstance(raw_usage, dict) else None
        comp_tok = raw_usage.get("completion_tokens") if isinstance(raw_usage, dict) else None
        usage_basic_ok = (
            type(prompt_tok) is int and prompt_tok >= 0
            and type(comp_tok) is int and comp_tok >= 0
        )
        raw_hit = entry.get("cache_hit")
        raw_reasoning = (
            (raw_usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
            if isinstance(raw_usage, dict) and isinstance(raw_usage.get("completion_tokens_details"), dict)
            else None
        )

        if not usage_basic_ok:
            usage_anomalies.append("unknown_or_invalid_usage")
        else:
            if prompt_tok > self.auth.approved_input_upper_bound:
                usage_anomalies.append(
                    f"prompt_tokens_exceeded_upper_bound:{prompt_tok}>{self.auth.approved_input_upper_bound}"
                )
            if comp_tok > req_max_tokens:
                usage_anomalies.append(f"completion_tokens_exceeded_max_tokens:{comp_tok}>{req_max_tokens}")
            if "total_tokens" in raw_usage:
                total_tok = raw_usage.get("total_tokens")
                if type(total_tok) is not int or total_tok != prompt_tok + comp_tok:
                    usage_anomalies.append(
                        f"total_tokens_mismatch:{total_tok}!={prompt_tok}+{comp_tok}"
                    )
            if raw_hit is not None:
                if type(raw_hit) is not int or raw_hit < 0 or raw_hit > prompt_tok:
                    usage_anomalies.append(f"invalid_cache_hit_tokens:{raw_hit!r}")
            if "prompt_cache_miss_tokens" in raw_usage and raw_usage.get("prompt_cache_miss_tokens") is not None:
                miss_tok = raw_usage.get("prompt_cache_miss_tokens")
                if type(miss_tok) is not int or miss_tok < 0:
                    usage_anomalies.append(f"invalid_cache_miss_tokens:{miss_tok!r}")
                elif type(raw_hit) is int and 0 <= raw_hit <= prompt_tok and (miss_tok + raw_hit != prompt_tok):
                    usage_anomalies.append(f"cache_split_mismatch:{raw_hit}+{miss_tok}!={prompt_tok}")
            if raw_reasoning is not None:
                if type(raw_reasoning) is not int or raw_reasoning < 0 or raw_reasoning > comp_tok:
                    usage_anomalies.append(f"invalid_reasoning_tokens:{raw_reasoning!r}")

        anomaly_reasons.extend(usage_anomalies)
        usage_trusted = usage_basic_ok and not usage_anomalies
        # 仅当返回模型与授权一致且用量完全可信时才按可信结算计入 known_cost；否则保留未知预留并保存原始用量待核
        trusted_settlement = model_ok and usage_trusted

        reported_cost_estimate: str | None = None
        if usage_basic_ok:
            est_cost, est_miss = settle_call_cost_rmb(
                prompt_tokens=prompt_tok,
                cache_hit_tokens=raw_hit,
                completion_tokens=comp_tok,
                miss_rate_per_million=self.auth.miss_rate_per_million,
                hit_rate_per_million=self.auth.hit_rate_per_million,
                output_rate_per_million=self.auth.output_rate_per_million,
            )
            reported_cost_estimate = fmt_decimal(est_cost)
        else:
            est_cost, est_miss = Decimal("0"), False

        if trusted_settlement:
            actual_cost = est_cost
            priced_as_miss = est_miss
            cost_str: str | None = fmt_decimal(actual_cost)
            retained = Decimal("0")
        else:
            actual_cost = Decimal("0")
            priced_as_miss = False
            cost_str = None
            retained = reserve_rmb

        outcome = "settled" if not anomaly_reasons else "anomaly"
        settled_rec = {
            "req_seq": req_seq,
            "slot_id": self._current_slot.get("slot_id"),
            "item_id": self._current_slot.get("item_id"),
            "path": self._current_slot.get("path"),
            "role": token["role"],
            "call_kind": token["call_kind"],
            "stage": token["stage"],
            "outcome": outcome,
            "served_model": served_model,
            "prompt_tokens": prompt_tok if usage_basic_ok else None,
            "cache_hit_tokens": raw_hit if (trusted_settlement and not priced_as_miss) else None,
            "cache_hit_priced_as_miss": priced_as_miss,
            "completion_tokens": comp_tok if usage_basic_ok else None,
            "reasoning_tokens": raw_reasoning if (type(raw_reasoning) is int and raw_reasoning >= 0) else None,
            "raw_usage": raw_usage_copy,
            "reported_cost_estimate_rmb": reported_cost_estimate if not trusted_settlement else None,
            "cost_rmb": cost_str,
            "retained_reserve_rmb": fmt_decimal(retained),
            "usage_known": trusted_settlement,
            "usage_trusted": usage_trusted,
            "error_code": None,
            "anomaly_reason": ";".join(anomaly_reasons) if anomaly_reasons else None,
            "finish_reason": finish_str if finish_str is not None else (str(finish_reason) if finish_reason is not None else None),
            "ts_utc": self._now_iso(),
        }
        try:
            self.ledger.append_settled(settled_rec)
        except OSError as exc:
            self._stop("ledger_settled_write_failed", req_seq=req_seq, detail={"error": str(exc)})

        if trusted_settlement:
            self.known_cost_rmb += actual_cost
        else:
            self.retained_reserve_rmb += retained

        if anomaly_reasons:
            self._stop(
                anomaly_reasons[0],
                req_seq=req_seq,
                detail={
                    "anomaly_reasons": anomaly_reasons,
                    "served_model": served_model,
                    "expected_model": self.auth.model,
                    "usage_trusted": usage_trusted,
                    "trusted_settlement": trusted_settlement,
                },
            )

        if self.known_cost_rmb + self.retained_reserve_rmb > self.auth.max_cost_rmb:
            self._stop(
                "settled_cost_exceeded_budget",
                req_seq=req_seq,
                detail={
                    "known_cost_rmb": fmt_decimal(self.known_cost_rmb),
                    "retained_reserve_rmb": fmt_decimal(self.retained_reserve_rmb),
                    "max_cost_rmb": fmt_decimal(self.auth.max_cost_rmb),
                },
            )
