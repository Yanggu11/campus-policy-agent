"""T13 第一步：Agent 标准 Function Calling 协议接入（复用 tools.py 三项只读工具与现有校验/预算/核验体系）。

安全与边界：
- 仅暴露 search_more / read_section / lookup_versions 三项只读工具的 JSON Schema（additionalProperties=False），
  不允许模型指定数据库连接、文件路径、SQL、doc_id/section_id 或私有资料访问权限。
- 所有参数经严格 JSON 解析 + 字段白名单 + app.agent.tools.validate_need 校验；
  所有执行复用 app.agent.tools.execute_call 与 ToolCtx（访问级别始终由服务端 ToolCtx.include_private 决定）。
- 每条 tool_call 均保留原始 tool_call_id，无论执行成功、被拒绝还是异常，都返回对应的 role="tool" 消息。
- 复用 G2 的轮次上限、每轮工具数上限、上下文上限、调用预算、时间预算、异常脱敏、引用校验与 T12 零新增调用核验。
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable

from app.agent.tools import (
    MAX_QUERY_CHARS,
    Call,
    ToolCtx,
    ToolResult,
    execute_call,
    seed_used,
    validate_need,
)
from app.answer import (
    MAX_RETRY_CONTEXT,
    MAX_SOURCE_CHARS,
    NOT_FOUND,
    SYSTEM,
    Answer,
    _fix_note,
    _user_note,
    answer_checker,
    build_context,
    generate,
    has_key,
    normalize_markers,
    question_lang,
    renumber,
    safe_llm_error_code,
    source_entry,
)
from app.config import settings
from app.llm import LLMError, LLMFormatError, chat_with_tools, collect, first_json
from app.retrieval.hits import Hit
from app.retrieval.pipeline import _same
from app.verify import Issue, check
from app.version_status import needs_notice, source_note

FC_ALLOWED_TOOLS = frozenset({"search_more", "read_section", "lookup_versions"})
FC_ALLOWED_ARGS: dict[str, frozenset[str]] = {
    "search_more": frozenset({"query"}),
    "read_section": frozenset({"source"}),
    "lookup_versions": frozenset({"source", "academic_year"}),
}
FC_REQUIRED_ARGS: dict[str, frozenset[str]] = {
    "search_more": frozenset({"query"}),
    "read_section": frozenset({"source"}),
    "lookup_versions": frozenset({"source"}),
}

# 标准 OpenAI 兼容 tools JSON Schema 定义（仅暴露最小必要只读参数）
FC_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_more",
            "description": "当现有资料缺少回答问题所需的信息或条件时，用新的法语或英语检索词补充检索校园制度文档。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "3-8 个法语或英语检索关键词（不超过 80 字符）。",
                        "minLength": 1,
                        "maxLength": MAX_QUERY_CHARS,
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_section",
            "description": "当某条编号资料仅为章节片段、需要补全同节相邻条款或例外说明时，按当前资料编号读取该节更完整内容。",
            "parameters": {
                "type": "object",
                "properties": {
                    "source": {
                        "type": "integer",
                        "description": "当前【资料】中实际存在的 1-based 来源编号。",
                        "minimum": 1,
                    },
                },
                "required": ["source"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_versions",
            "description": "当问题涉及特定学年、历史变更或版本适用性时，按当前资料编号查询同族文档的版本状态与适用版本。",
            "parameters": {
                "type": "object",
                "properties": {
                    "source": {
                        "type": "integer",
                        "description": "当前【资料】中实际存在的 1-based 来源编号。",
                        "minimum": 1,
                    },
                    "academic_year": {
                        "type": "string",
                        "description": "可选的目标学年，必须为相邻两年的 YYYY-YY 格式（例如 2025-26）。",
                        "pattern": r"^\d{4}-\d{2}$",
                    },
                },
                "required": ["source"],
                "additionalProperties": False,
            },
        },
    },
]

# 仅替换通用提示中要求立即拒答的第 4 条，保留共用的引用和适用条件规则。
SYSTEM_FC = re.sub(
    r"^4\. .*",
    "4. 每轮先逐项核对用户明确问到的核心事项和关键条件。只有相关背景不算有依据。"
    "全部有依据就直接作答，不调用工具。范围内的核心事项缺少依据且本轮有可用工具时，必须先调用合适的工具，收到结果后重新核对。",
    SYSTEM.rsplit("\n只输出 JSON", 1)[0],
    count=1,
    flags=re.MULTILINE,
) + """
8. 根据缺口选择工具，直接发起工具调用，不要用文字描述调用计划。source 只能填写当前【资料】中已有的编号。
- search_more 用于缺少相关条款或关键条件时，用新的法语或英语关键词搜索。
- read_section 用于已有相关章节片段，需要补读同节相邻条款、条件或例外时。
- lookup_versions 用于需要核对学年、历史变更或现有资料的版本适用性时。
9. 仅当问题超出校园制度范围，或工具预算已用尽（本轮没有可用工具）且核心事项仍缺少依据时，才将 found 设为 false。简述缺少的依据，资料提供了负责部门或联系方式时可附上并标注出处。
10. 工具返回的补充资料会带有新的编号 [N]，请在最终回答中一并正确标注引用编号；【版本说明】仅供核对，不是可引用出处，不要为它编引用编号。
11. 最终回答时请输出 JSON：{"found": true 或 false, "answer": "回答正文"}。"""


@dataclass
class ParsedToolCall:
    """单条标准 tool_call 经协议解析与 validate_need 校验后的结构。"""
    call_id: str
    tool_name: str
    raw_arguments: str
    raw_tool_call: dict[str, Any] | None = None
    call: Call | None = None
    status: str = "ok"          # ok / invalid / duplicate
    reason: str = ""
    protocol_valid: bool = True  # False 表示缺失/空白/错误类型/同轮重复 id，不得进入协议消息历史


def _extract_valid_call_id(raw_tc: Any) -> str | None:
    """仅接受非空字符串形式的 tool_call.id；绝不伪造缺失或错误类型的编号。"""
    if not isinstance(raw_tc, dict):
        return None
    raw_id = raw_tc.get("id")
    if not isinstance(raw_id, str) or not raw_id.strip():
        return None
    return raw_id.strip()


def _parse_single_raw_call(raw_tc: Any) -> tuple[str, str, str, dict[str, Any] | None, str, bool]:
    """解析单条 tool_call 的 id、name、arguments JSON，并校验白名单与禁止越权额外字段。

    返回 (tc_id, name, raw_args_str, args_obj, err_reason, protocol_valid)。
    """
    if not isinstance(raw_tc, dict):
        return "", "", "", None, "tool_call_not_dict", False
    tc_id = _extract_valid_call_id(raw_tc)
    if tc_id is None:
        fn_peek = raw_tc.get("function") if isinstance(raw_tc.get("function"), dict) else {}
        name_peek = str(fn_peek.get("name") or "").strip()
        return "", name_peek, "", None, "invalid_tool_call_id", False

    fn = raw_tc.get("function")
    if not isinstance(fn, dict):
        return tc_id, "", "", None, "missing_function", True
    name = fn.get("name")
    if not isinstance(name, str) or not name.strip():
        return tc_id, "", "", None, "missing_tool_name", True
    name = name.strip()
    raw_args = fn.get("arguments")
    if isinstance(raw_args, dict):
        args_obj: Any = raw_args
        raw_args_str = json.dumps(raw_args, ensure_ascii=False)
    elif isinstance(raw_args, str):
        raw_args_str = raw_args
        try:
            args_obj = json.loads(raw_args) if raw_args.strip() else {}
        except ValueError:
            return tc_id, name, raw_args_str, None, "invalid_json_arguments", True
    else:
        return tc_id, name, str(raw_args or ""), None, "invalid_arguments_type", True

    if not isinstance(args_obj, dict):
        return tc_id, name, raw_args_str, None, "arguments_not_object", True

    if name not in FC_ALLOWED_TOOLS:
        return tc_id, name, raw_args_str, None, "unknown_tool", True

    # 严格字段白名单：拦截任何未在 schema 中声明的额外参数（如 include_private / db / sql / path / doc_id）
    extra_keys = set(args_obj.keys()) - FC_ALLOWED_ARGS[name]
    if extra_keys:
        return tc_id, name, raw_args_str, None, "unexpected_arguments", True

    missing_keys = [k for k in FC_REQUIRED_ARGS[name] if k not in args_obj or args_obj[k] is None]
    if missing_keys:
        return tc_id, name, raw_args_str, None, f"missing_required_argument:{','.join(sorted(missing_keys))}", True

    return tc_id, name, raw_args_str, args_obj, "", True


def parse_fc_tool_calls(
    raw_tool_calls: list[dict[str, Any]],
    context: list[Hit],
    used: set[tuple[str, ...]],
    *,
    max_calls: int = 2,
) -> list[ParsedToolCall]:
    """将标准 OpenAI tool_calls 映射为经过 validate_need 校验的 ParsedToolCall 列表。

    安全处理编号关联：
    - 缺失、空白或非字符串 id 拒绝执行，且 protocol_valid=False（不写入消息历史）；
    - 同轮重复出现的 id 全部拒绝执行，且 protocol_valid=False（避免无法可靠关联或发送非法重复 id）。
    """
    # 预先统计本轮所有合法非空 id 的出现频次，拦截同轮重复 id
    id_counts: dict[str, int] = {}
    for raw_tc in raw_tool_calls:
        cid = _extract_valid_call_id(raw_tc)
        if cid is not None:
            id_counts[cid] = id_counts.get(cid, 0) + 1
    dup_ids = {cid for cid, cnt in id_counts.items() if cnt > 1}

    results: list[ParsedToolCall] = []
    seen = set(used)
    accepted_count = 0

    for raw_tc in raw_tool_calls:
        tc_id, name, raw_args_str, args_obj, err, proto_ok = _parse_single_raw_call(raw_tc)
        raw_dict = raw_tc if isinstance(raw_tc, dict) else None
        if not proto_ok:
            results.append(
                ParsedToolCall(tc_id, name, raw_args_str, raw_dict, None, "invalid", err, protocol_valid=False)
            )
            continue

        if tc_id in dup_ids:
            results.append(
                ParsedToolCall(
                    tc_id, name, raw_args_str, raw_dict, None, "invalid", "duplicate_tool_call_id", protocol_valid=False
                )
            )
            continue

        if err:
            results.append(ParsedToolCall(tc_id, name, raw_args_str, raw_dict, None, "invalid", err, protocol_valid=True))
            continue

        if accepted_count >= max_calls:
            results.append(
                ParsedToolCall(tc_id, name, raw_args_str, raw_dict, None, "invalid", "exceeded_round_limit", protocol_valid=True)
            )
            continue

        need_item = {"tool": name, **args_obj}
        calls, rejected = validate_need(
            [need_item],
            context,
            seen,
            fallback_queries=None,
            max_calls=1,
        )
        if calls:
            c = calls[0]
            seen.add(c.key)
            accepted_count += 1
            results.append(ParsedToolCall(tc_id, name, raw_args_str, raw_dict, c, "ok", "", protocol_valid=True))
        else:
            rej = rejected[0] if rejected else {"status": "invalid", "reason": "validation_failed"}
            results.append(
                ParsedToolCall(
                    tc_id,
                    name,
                    raw_args_str,
                    raw_dict,
                    None,
                    str(rej.get("status") or "invalid"),
                    str(rej.get("reason") or "validation_failed"),
                    protocol_valid=True,
                )
            )
    return results


def _format_hit_for_tool_message(n: int, h: Hit) -> str:
    text = h.text if len(h.text) <= MAX_SOURCE_CHARS else h.text[:MAX_SOURCE_CHARS] + "……"
    return f"[{n}] 出处：{h.citation}{source_note(h.validity, h.version_note, h.version_code)}\n{text}"


def _chunk_set(h: Hit) -> set[str]:
    if h.chunk_ids:
        return set(h.chunk_ids)
    return {h.chunk_id} if h.chunk_id else set()


def _hit_ref(h: Hit) -> dict[str, Any]:
    cids = list(h.chunk_ids) if h.chunk_ids else ([h.chunk_id] if h.chunk_id else [])
    return {"doc_id": h.doc_id, "section_id": h.section_id, "chunk_ids": cids}


_FC_ANSWER_CHECK = answer_checker(sufficiency=False)
_FENCED_JSON_RE = re.compile(r"^```(json)?\s*\n?(.*?)\n?```$", re.S | re.I)
_LEADING_CITE_TEXT_RE = re.compile(r"^(?:[\[【]\s*\d+(?:\s*[,，、]\s*\d+)*\s*[\]】]\s*)+(.+)$", re.S)
_CITE_MARKER_RE = re.compile(r"\[\d+\]")


def _format_error_answer(reason: str, context: list[Hit], *, warnings: list[str] | None = None) -> Answer:
    return Answer(
        text="",
        found=False,
        sources=[source_entry(i, h) for i, h in enumerate(context, 1)],
        warnings=list(warnings or []),
        error=f"大模型调用失败（{reason}）；下面是检索到的原文",
        sufficiency=None,
        context=[source_entry(i, h) for i, h in enumerate(context, 1)],
    )


def _extract_structured_candidate(text_stripped: str) -> tuple[str, bool]:
    """区分结构化 JSON（含 Markdown 代码块包裹）与普通文本（含以 `[1]` 引用开头的自然语言）。

    返回 (待解析文本, 是否按结构化 JSON 校验)。
    """
    m_fence = _FENCED_JSON_RE.match(text_stripped)
    if m_fence:
        is_json_tag = bool(m_fence.group(1))
        inner = m_fence.group(2).strip()
        if is_json_tag or inner.startswith(("{", "[")):
            return inner, True

    if text_stripped.startswith("{"):
        return text_stripped, True

    if text_stripped.startswith("["):
        # 以合法引用标记开头的普通文本（如 "[1] 支持此说法。"）不应误判为 JSON 数组
        m_lead = _LEADING_CITE_TEXT_RE.match(text_stripped)
        if m_lead and m_lead.group(1).strip():
            return text_stripped, False
        return text_stripped, True

    return text_stripped, False


def _parse_final_content(content: str, context: list[Hit], lang: str) -> Answer:
    """解析模型最终作答内容，统一处理结构化输出、Markdown 代码块包裹的结构化输出和普通文本。

    - 结构化输出复用 app.answer.answer_checker 严格校验：
      `found` 必须为布尔值，`answer` 必须为字符串，`found=True` 时正文不能为空；不合法即判格式错误。
    - 清理引用标记后若 `found=True` 的回答没有实际文字内容（如 `"[1]"` 或 `"[99]"`），判格式错误。
    - 保留纯文本正常回答（含 `[1] 支持此说法。`）与 `{"found": false, "answer": "..."}` 正常拒答。
    """
    text_stripped = (content or "").strip()
    if not text_stripped:
        return _format_error_answer("输出缺必要字段", context)

    candidate, looks_like_json = _extract_structured_candidate(text_stripped)
    found_flag: bool = True
    raw = text_stripped

    if looks_like_json:
        try:
            obj = first_json(candidate)
        except (ValueError, AttributeError):
            return _format_error_answer("JSON 格式有误", context)
        if not isinstance(obj, dict):
            return _format_error_answer("返回的 JSON 不是对象", context)
        err = _FC_ANSWER_CHECK(obj)
        if err is not None:
            return _format_error_answer("输出缺必要字段", context)
        found_flag = obj["found"]
        raw = obj["answer"]

    text, order, invalid = renumber(raw, len(context))
    sources = [source_entry(i, context[old - 1]) for i, old in enumerate(order, 1)]
    warnings: list[str] = []
    if invalid:
        warnings.append(f"去掉了不存在的引用编号：{invalid}")

    # 去掉所有引用标记与纯标点空白后无实际回答正文，绝不能判定为有效成功回答
    body_without_cites = _CITE_MARKER_RE.sub("", text).strip(" \t\r\n.,;:!?。，；：！？、")
    if found_flag and not body_without_cites:
        return _format_error_answer("输出缺必要字段", context, warnings=warnings)

    found = found_flag and bool(body_without_cites)
    if found and not order:
        warnings.append("回答没有标出处，可能不可靠")
    if any(needs_notice(s["validity"], s["version"]) for s in sources):
        warnings.append("部分依据不是当前适用的版本（旧版、已归档或适用于其他学年），请留意时效")
    if not found and not text:
        text = NOT_FOUND[lang]
    return Answer(
        text=text,
        found=found,
        sources=sources,
        warnings=warnings,
        raw=normalize_markers(raw),
        cited=order,
        sufficiency="full" if found else "none",
        context=[source_entry(i, h) for i, h in enumerate(context, 1)],
    )


def _normalize_error_usage(calls: list[dict[str, Any]], exc: LLMError, elapsed: float) -> list[dict[str, Any]]:
    """保留异常路径中接口已返回的用量，并补齐失败类型、截断标记或未知用量标记（绝不重复记账）。"""
    err_code = safe_llm_error_code(exc)
    is_trunc = isinstance(exc, LLMFormatError) and bool(getattr(exc, "truncated", False))
    if calls:
        out: list[dict[str, Any]] = []
        for entry in calls:
            rec = dict(entry)
            if not rec.get("error"):
                rec["error"] = "truncated" if is_trunc else err_code
            if is_trunc:
                rec["truncated"] = True
            if rec.get("prompt") is None and rec.get("completion") is None:
                rec["usage_unknown"] = True
            out.append(rec)
        return out
    # 极少数未经过 _record 的异常路径：显式标记用量未知，避免把实际发生的调用算成零费用
    rec = {
        "role": "answer",
        "seconds": round(elapsed, 2),
        "error": "truncated" if is_trunc else err_code,
        "usage_unknown": True,
    }
    if is_trunc:
        rec["truncated"] = True
    return [rec]


def answer_agent_fc(
    q: str,
    hits: list[Hit],
    tool_ctx: ToolCtx,
    *,
    v1: bool = True,
    v23: bool = True,
    condition_align: bool | None = None,
    initial_llm_calls: int = 0,
    started: float | None = None,
    max_rounds: int = 2,
    max_tools_per_round: int = 2,
    max_context: int = MAX_RETRY_CONTEXT,
    max_llm_calls: int = 5,
    time_budget: float = 8.0,
    clock: Callable[[], float] | None = None,
    on_event: Callable[[dict], None] | None = None,
) -> Answer:
    """标准 Function Calling Agent 闭环（可选接入 agent 路径，默认关闭）。"""
    _clock = time.perf_counter if clock is None else clock
    t_start = _clock() if started is None else started
    lang = question_lang(q)

    def emit(ev: dict[str, Any]) -> None:
        if on_event is not None:
            on_event(ev)

    if not hits:
        return Answer(NOT_FOUND[lang], False, warnings=["检索没有返回任何结果"])
    if not has_key("answer"):
        return Answer(
            "",
            False,
            error="回答生成环节没有配置密钥（DEEPSEEK_API_KEY / QWEN_API_KEY），无法生成回答；下面是检索到的原文",
            sources=[source_entry(i, h) for i, h in enumerate(hits, 1)],
        )

    context: list[Hit] = list(hits)
    used: set[tuple[str, ...]] = seed_used(tool_ctx.rewrite)
    version_notes: list[str] = []
    needs_clarification = False
    tool_calls_log: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []
    timing: dict[str, float] = {}
    usage: dict[str, list[dict]] = {}
    llm_calls = max(0, initial_llm_calls)
    rounds = 0
    stop_reason = "full"

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_FC},
        {"role": "user", "content": f"【资料】\n{build_context(context)}\n\n【问题】\n{q}"},
    ]

    final_ans: Answer | None = None
    allow_tools = bool(v1 and max_rounds > 0)

    while True:
        remaining = max_llm_calls - llm_calls
        if remaining <= 0:
            stop_reason = "budget"
            trace.append({"node": f"generate_{rounds + 1}", "round": rounds, "skipped": True, "reason": "budget"})
            emit({"stage": "generate", "status": "skipped", "round": rounds + 1, "reason": "budget"})
            break

        # 仅剩 1 次调用预算、已达最大工具轮次或超时时，本轮禁用 tools 强制直接收口作答
        can_use_tools_now = (
            allow_tools
            and rounds < max_rounds
            and remaining >= 2
            and not (rounds >= 1 and (_clock() - t_start) > time_budget)
        )
        if allow_tools and not can_use_tools_now and rounds >= 1 and (_clock() - t_start) > time_budget:
            stop_reason = "time"
        elif allow_tools and not can_use_tools_now and rounds >= max_rounds:
            stop_reason = "max_rounds"
        elif allow_tools and not can_use_tools_now and remaining == 1:
            stop_reason = "budget"

        stage_name = f"generate_{rounds + 1}"
        emit({"stage": "generate", "status": "start", "round": rounds + 1})
        t0 = _clock()
        calls: list[dict[str, Any]] = []
        try:
            with collect() as calls:
                resp = chat_with_tools(
                    messages,
                    tools=FC_TOOL_SCHEMAS if can_use_tools_now else None,
                    tool_choice="auto" if can_use_tools_now else None,
                    role="answer",
                    max_tokens=settings.answer_max_tokens,
                    private=any(h.access != "public" for h in context),
                )
        except LLMError as exc:
            elapsed = _clock() - t0
            timing[stage_name] = round(elapsed, 2)
            usage[stage_name] = _normalize_error_usage(calls, exc, elapsed)
            llm_calls += max(1, len(calls))
            stop_reason = "error"
            final_ans = Answer(
                "",
                False,
                error=f"大模型调用失败（{safe_llm_error_code(exc)}）；下面是检索到的原文",
                sources=[source_entry(i, h) for i, h in enumerate(context, 1)],
            )
            trace.append({
                "node": stage_name,
                "round": rounds,
                "error": True,
                "error_type": safe_llm_error_code(exc),
                "truncated": isinstance(exc, LLMFormatError) and bool(getattr(exc, "truncated", False)),
                "ms": round(elapsed * 1000),
            })
            emit({"stage": "generate", "status": "done", "round": rounds + 1, "error": True, "ms": round(elapsed * 1000)})
            break

        elapsed = _clock() - t0
        ms = round(elapsed * 1000)
        timing[stage_name] = round(elapsed, 2)
        if calls:
            usage[stage_name] = calls
        llm_calls += max(1, len(calls))

        # 情况 1：模型直接作答（无 tool_calls，或本轮已禁用工具）
        if not resp.tool_calls or not can_use_tools_now:
            final_ans = _parse_final_content(resp.content, context, lang)
            if final_ans.error:
                stop_reason = "error"
            elif rounds == 0 and stop_reason == "full":
                stop_reason = "direct_answer"
            trace.append({
                "node": stage_name,
                "round": rounds,
                "found": final_ans.found,
                "error": bool(final_ans.error),
                "tool_calls": 0,
                "ms": ms,
            })
            emit({"stage": "generate", "status": "done", "round": rounds + 1, "found": final_ans.found, "ms": ms})
            break

        # 情况 2：模型提出标准 tool_calls → 先校验编号与协议合法性，再决定是否写入消息历史与执行
        parsed = parse_fc_tool_calls(
            resp.tool_calls,
            context,
            used,
            max_calls=max_tools_per_round,
        )
        wire_items = [p for p in parsed if p.protocol_valid and p.raw_tool_call is not None]
        if wire_items:
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": resp.content or "",
                "tool_calls": [p.raw_tool_call for p in wire_items],
            }
            messages.append(assistant_msg)
        trace.append({
            "node": stage_name,
            "round": rounds,
            "tool_calls": len(resp.tool_calls),
            "ms": ms,
        })
        emit({"stage": "generate", "status": "done", "round": rounds + 1, "tool_calls": len(resp.tool_calls), "ms": ms})

        t_tools = _clock()
        emit({
            "stage": "tools",
            "status": "start",
            "round": rounds + 1,
            "tools": [p.tool_name for p in parsed],
        })

        added_any = False
        all_duplicate = bool(parsed) and all(p.status == "duplicate" for p in parsed)
        all_rejected = bool(parsed) and all(p.call is None for p in parsed)
        exec_errors = 0
        exec_count = 0

        for item in parsed:
            if item.call is None:
                tool_calls_log.append({
                    "round": rounds + 1,
                    "tool_call_id": item.call_id,
                    "tool": item.tool_name,
                    "status": item.status,
                    "accepted": False,
                    "reason": item.reason,
                    "added": 0,
                    "ms": 0,
                    "error": item.reason,
                })
                # 仅对协议合法（有唯一合法 tool_call_id）的调用回传 role="tool"；缺失/重复 id 不写入消息历史
                if item.protocol_valid:
                    messages.append({
                        "role": "tool",
                        "tool_call_id": item.call_id,
                        "name": item.tool_name or "unknown",
                        "content": json.dumps(
                            {"status": item.status, "error": item.reason},
                            ensure_ascii=False,
                        ),
                    })
                continue

            call = item.call
            exec_count += 1
            cur_ctx = ToolCtx(
                conn=tool_ctx.conn,
                index=tool_ctx.index,
                get_embedder=tool_ctx.get_embedder,
                model=tool_ctx.model,
                question=tool_ctx.question,
                rewrite=tool_ctx.rewrite,
                context=list(context),
                include_private=tool_ctx.include_private,
                has_vectors=tool_ctx.has_vectors,
                versions=tool_ctx.versions,
                as_of=tool_ctx.as_of,
            )
            remaining_slots = max(1, max_context - len(context))
            res: ToolResult = execute_call(cur_ctx, call, search_limit=min(4, remaining_slots))

            if res.status == "error":
                exec_errors += 1
                tool_calls_log.append({
                    "round": rounds + 1,
                    "tool_call_id": item.call_id,
                    "tool": call.tool,
                    "args": call.trace_args(),
                    "status": "error",
                    "accepted": False,
                    "added": 0,
                    "ms": res.info.get("ms", 0),
                    "error": res.error,
                })
                messages.append({
                    "role": "tool",
                    "tool_call_id": item.call_id,
                    "name": call.tool,
                    "content": json.dumps(
                        {"status": "error", "error": res.error or "ToolError"},
                        ensure_ascii=False,
                    ),
                })
                continue

            # 执行成功或 no_new：记入去重集合
            used.add(call.key)
            formatted_blocks: list[str] = []
            added_refs: list[dict[str, Any]] = []

            if call.tool == "read_section" and res.hits and call.source is not None:
                exp = res.hits[0]
                idx0 = call.source - 1
                if 0 <= idx0 < len(context):
                    context[idx0] = exp
                    formatted_blocks.append(_format_hit_for_tool_message(call.source, exp))
                    added_refs.append(_hit_ref(exp))
                    added_any = True
            else:
                for nh in res.hits:
                    if len(context) >= max_context:
                        break
                    if any(_same(nh, old) for old in context):
                        continue
                    context.append(nh)
                    new_n = len(context)
                    formatted_blocks.append(_format_hit_for_tool_message(new_n, nh))
                    added_refs.append(_hit_ref(nh))
                    added_any = True

            if res.note and res.note not in version_notes:
                version_notes.append(res.note)
                added_any = True
            if res.needs_clarification:
                needs_clarification = True

            payload: dict[str, Any] = {
                "status": res.status,
                "added": len(formatted_blocks),
            }
            if formatted_blocks:
                payload["sources"] = formatted_blocks
            if res.note:
                payload["version_note"] = res.note
            if res.needs_clarification:
                payload["needs_clarification"] = True

            tool_calls_log.append({
                "round": rounds + 1,
                "tool_call_id": item.call_id,
                "tool": call.tool,
                "args": call.trace_args(),
                "status": res.status,
                "accepted": res.status == "ok",
                "added": len(formatted_blocks),
                "added_evidence": added_refs,
                "has_note": bool(res.note),
                "ms": res.info.get("ms", 0),
                "error": None,
            })
            messages.append({
                "role": "tool",
                "tool_call_id": item.call_id,
                "name": call.tool,
                "content": json.dumps(payload, ensure_ascii=False),
            })

        tools_ms = round((_clock() - t_tools) * 1000)
        timing[f"tools_{rounds + 1}"] = round(_clock() - t_tools, 2)
        trace.append({
            "node": f"tools_{rounds + 1}",
            "round": rounds + 1,
            "executed": exec_count,
            "errors": exec_errors,
            "added_any": added_any,
            "ms": tools_ms,
        })
        emit({"stage": "tools", "status": "done", "round": rounds + 1, "ms": tools_ms})
        rounds += 1

        # 如果本轮全重复 / 全拒绝 / 全出错 / 无新增，下一轮禁止继续调工具，直接收口作答
        if all_duplicate:
            allow_tools = False
            stop_reason = "repeat"
        elif all_rejected or (exec_count > 0 and exec_errors == exec_count) or not added_any:
            allow_tools = False
            stop_reason = "error" if (exec_count > 0 and exec_errors == exec_count) else "no_new"

    if final_ans is None:
        final_ans = Answer(
            "",
            False,
            error="已达到模型调用预算上限，无法继续生成回答",
            sources=[source_entry(i, h) for i, h in enumerate(context, 1)],
        )

    info: dict[str, Any] = {
        "v1": v1,
        "v23": v23,
        "engine": "agent",
        "function_calling": True,
        "rounds": rounds,
        "llm_calls": llm_calls,
        "stop_reason": stop_reason,
        "needs_clarification": needs_clarification,
        "tool_calls": tool_calls_log,
        "version_notes": version_notes,
        "trace": trace,
    }

    # 复用现有 V2/V3 核验与 T12 零新增调用语义
    if v23 and final_ans.found:
        use_cond = settings.verify_condition_align if condition_align is None else condition_align
        ctx_srcs = [source_entry(i, h) for i, h in enumerate(context, 1)]
        t_chk = _clock()
        legacy_issues: list[Issue] = check(final_ans.raw, ctx_srcs, condition_align=False)
        all_issues: list[Issue] = (
            check(final_ans.raw, ctx_srcs, question=q, condition_align=True)
            if use_cond
            else legacy_issues
        )
        timing["check"] = round(_clock() - t_chk, 2)
        info["issues_first"] = [asdict(i) for i in all_issues]
        trace.append({"node": "check", "issues": len(all_issues), "ms": round((_clock() - t_chk) * 1000)})

        # 仅当原规则报警且仍有调用预算时才进入重写（严格保持 T12 零新增调用语义）
        if legacy_issues:
            if llm_calls < max_llm_calls:
                t_rw = _clock()
                with collect() as rw_calls:
                    rewritten = generate(
                        q,
                        context,
                        sufficiency=False,
                        feedback=(final_ans.raw, [_fix_note(i) for i in all_issues]),
                        extra_note="\n\n".join(version_notes),
                        max_format_retries=1 if (max_llm_calls - llm_calls) >= 2 else 0,
                    )
                timing["rewrite"] = round(_clock() - t_rw, 2)
                if rw_calls:
                    usage["rewrite"] = rw_calls
                llm_calls += max(1, len(rw_calls))
                info["rewritten"] = bool(not rewritten.error and rewritten.found)
                if info["rewritten"]:
                    final_ans = rewritten
            else:
                stop_reason = "budget"
                trace.append({"node": "rewrite", "skipped": True, "reason": "budget"})

        t_fin = _clock()
        left = check(final_ans.text, final_ans.sources, question=q, condition_align=use_cond)
        timing["check_final"] = round(_clock() - t_fin, 2)
        info["issues_left"] = [asdict(i) for i in left]
        final_ans.warnings = list(final_ans.warnings) + [_user_note(i) for i in left]
        trace.append({"node": "check_final", "issues_left": len(left), "ms": round((_clock() - t_fin) * 1000)})

    info["llm_calls"] = llm_calls
    info["stop_reason"] = stop_reason
    info["timing"] = timing
    info["usage"] = usage
    final_ans.verify = info
    return final_ans
