"""T13 第一步：标准 Function Calling 离线协议与边界测试（零外部模型调用）。

覆盖：
1. 完整 HTTP 协议往返（mock httpx.post）：检查请求体 tools JSON Schema、响应 tool_calls、
   工具执行、role="tool" + tool_call_id 关联与最终回答引用；
2. 模型直接回答；
3. 分别调用 search_more / read_section / lookup_versions 三项只读工具并正确引用；
4. 未知工具、非法 JSON、参数缺失、参数越界；
5. 非法引用与越权参数拦截（include_private / sql / path / doc_id 等）；
6. 重复请求、调用预算耗尽、时间预算停止；
7. 工具执行异常脱敏（不泄露内部异常正文）；
8. 默认关闭与旧结构化路径兼容性；
9. 与 T12 条件核验零新增调用语义兼容。
"""
from __future__ import annotations

import copy
import json
from typing import Any

import httpx

from app.agent.fc import FC_TOOL_SCHEMAS, _parse_final_content, parse_fc_tool_calls
from app.agent.graph import answer_agent
from app.agent.run import AskOptions, Prepared, answer_prepared
from app.agent.tools import ToolCtx, ToolResult
from app.config import settings
from app.llm import ToolChatResponse, collect
from app.retrieval.hits import Hit
from app.retrieval.rewrite import Rewrite


def _hit(
    cid: str,
    doc_id: str,
    text: str,
    *,
    section_id: str = "",
    title: str = "Guide 2026-27",
    access: str = "public",
    validity: str = "active",
    version_code: str = "",
    version_note: str = "",
) -> Hit:
    return Hit(
        chunk_id=cid,
        score=1.0,
        text=text,
        lang="en",
        doc_id=doc_id,
        title=title,
        path=["Section"],
        page=1,
        version="2026-27",
        effective_from=None,
        validity=validity,
        access=access,
        source_url="",
        section_id=section_id or f"{doc_id}#h1",
        chunk_ids=[cid],
        version_code=version_code,
        version_note=version_note,
    )


def _ctx(hits: list[Hit], q: str = "What is the CVEC fee?", *, include_private: bool = False) -> ToolCtx:
    return ToolCtx(
        conn=None,
        index=None,
        get_embedder=lambda: None,
        model="m",
        question=q,
        rewrite=Rewrite(q, [q], "none"),
        context=list(hits),
        include_private=include_private,
        has_vectors=False,
        versions=False,
        as_of=None,
    )


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, Any]):
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self._payload


# ---------- 1. 完整 HTTP 协议测试（真实经过 app.llm.chat_with_tools + httpx.post） ----------

def test_full_protocol_roundtrip_via_httpx_post(monkeypatch):
    h1 = _hit("cl-001#h1:0", "cl-001", "CVEC is mandatory for most students.")
    h2 = _hit("cl-002#h1:0", "cl-002", "For 2025/2026, the CVEC amount is 105 euros.")
    q = "How much is the CVEC?"

    monkeypatch.setattr(settings, "llm_preset", "formal")
    monkeypatch.setattr(settings, "deepseek_api_key", "test-offline-key")
    monkeypatch.setattr(settings, "deepseek_base_url", "https://api.deepseek.com")

    sent_bodies: list[dict[str, Any]] = []
    responses = [
        {
            "model": "deepseek-flash",
            "usage": {"prompt_tokens": 100, "completion_tokens": 25},
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call_fc_01",
                        "type": "function",
                        "function": {
                            "name": "search_more",
                            "arguments": json.dumps({"query": "CVEC amount euros 2025 2026"}),
                        },
                    }],
                },
            }],
        },
        {
            "model": "deepseek-flash",
            "usage": {"prompt_tokens": 180, "completion_tokens": 40},
            "choices": [{
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": json.dumps({
                        "found": True,
                        "answer": "CVEC is mandatory [1], and for 2025/2026 the amount is 105 euros [2].",
                    }),
                },
            }],
        },
    ]

    def fake_post(url, *, headers, json, timeout):
        assert url == "https://api.deepseek.com/chat/completions"
        # 保存独立深拷贝快照，防止后续轮次原地修改 messages 污染前一轮断言
        sent_bodies.append(copy.deepcopy(json))
        return _FakeHTTPResponse(responses[len(sent_bodies) - 1])

    monkeypatch.setattr("app.llm.httpx.post", fake_post)

    def fake_search_more(ctx, queries, limit=4, **kw):
        assert ctx.include_private is False
        assert queries == ["CVEC amount euros 2025 2026"]
        return ToolResult(hits=[h2], status="ok", info={"tool": "search_more", "status": "ok", "added": 1, "ms": 3})

    monkeypatch.setattr("app.agent.tools.search_more", fake_search_more)

    ans = answer_agent(q, [h1], _ctx([h1], q), v1=True, v23=True, function_calling=True)

    # 1) 验证实际发送的第 1 轮 HTTP 请求体快照未被第 2 轮污染
    assert len(sent_bodies) == 2
    req1, req2 = sent_bodies
    assert len(req1["messages"]) == 2
    assert [m["role"] for m in req1["messages"]] == ["system", "user"]
    prompt = req1["messages"][0]["content"]
    assert "资料不足以回答时，found 设为 false" not in prompt
    assert "必须先调用合适的工具" in prompt
    assert "工具预算已用尽" in prompt
    assert "tools" in req1 and len(req1["tools"]) == 3
    tool_names = [t["function"]["name"] for t in req1["tools"]]
    assert tool_names == ["search_more", "read_section", "lookup_versions"]
    assert all(name in prompt for name in tool_names)
    for schema in req1["tools"]:
        params = schema["function"]["parameters"]
        assert params["additionalProperties"] is False
        forbidden = {"include_private", "db", "conn", "sql", "path", "doc_id", "section_id"}
        assert not (set(params["properties"].keys()) & forbidden)
    assert req1["tool_choice"] == "auto"

    # 2) 验证第二轮请求中完整携带 assistant(tool_calls) 与对应 tool_call_id 的 role="tool"
    msgs2 = req2["messages"]
    assert msgs2[-2]["role"] == "assistant"
    assert msgs2[-2]["tool_calls"][0]["id"] == "call_fc_01"
    tool_msg = msgs2[-1]
    assert tool_msg["role"] == "tool"
    assert tool_msg["tool_call_id"] == "call_fc_01"
    assert tool_msg["name"] == "search_more"
    tool_payload = json.loads(tool_msg["content"])
    assert tool_payload["status"] == "ok" and tool_payload["added"] == 1
    assert "[2]" in tool_payload["sources"][0]

    # 3) 验证最终回答、引用重排与轨迹元数据
    assert ans.found is True
    assert "105 euros" in ans.text
    assert [s["doc_id"] for s in ans.sources] == ["cl-001", "cl-002"]
    assert ans.verify["function_calling"] is True
    assert ans.verify["llm_calls"] == 2
    assert ans.verify["tool_calls"][0]["tool_call_id"] == "call_fc_01"
    assert ans.verify["issues_left"] == []


# ---------- 2. 模型直接回答 ----------

def test_fc_direct_answer_without_tool_calls(monkeypatch):
    h1 = _hit("cl-001#h1:0", "cl-001", "CVEC costs 105 euros.")
    q = "How much is CVEC?"
    monkeypatch.setattr("app.agent.fc.has_key", lambda role="answer": True)
    seen_tools: list[Any] = []

    def fake_chat(messages, *, tools=None, **kw):
        seen_tools.append(tools)
        return ToolChatResponse(
            content=json.dumps({"found": True, "answer": "CVEC costs 105 euros [1]."}),
            tool_calls=[],
            finish_reason="stop",
            raw_message={"role": "assistant", "content": ""},
        )

    monkeypatch.setattr("app.agent.fc.chat_with_tools", fake_chat)
    ans = answer_agent(q, [h1], _ctx([h1], q), v1=True, v23=True, function_calling=True)
    assert len(seen_tools) == 1 and seen_tools[0] == FC_TOOL_SCHEMAS
    assert ans.found is True
    assert ans.verify["stop_reason"] == "direct_answer"
    assert ans.verify["tool_calls"] == []
    assert ans.verify["llm_calls"] == 1


# ---------- 3. 分别调用 read_section 与 lookup_versions ----------

def test_fc_read_section_and_lookup_versions_tools(monkeypatch):
    h1 = _hit("cl-001#h1:0", "cl-001", "Partial section about housing.")
    h1_full = _hit("cl-001#h1:0", "cl-001", "Partial section about housing. Rent is 420 euros per month.")
    h2_ver = _hit("cl-002#h1:0", "cl-002", "2026-27 rules: rent is 435 euros per month.")
    monkeypatch.setattr("app.agent.fc.has_key", lambda role="answer": True)

    # 3a. read_section 原位扩读 [1]
    step = {"n": 0}

    def fake_chat_rs(messages, *, tools=None, **kw):
        step["n"] += 1
        if step["n"] == 1:
            return ToolChatResponse(
                content="",
                tool_calls=[{"id": "call_rs", "type": "function", "function": {"name": "read_section", "arguments": '{"source": 1}'}}],
                finish_reason="tool_calls",
                raw_message={},
            )
        tmsg = messages[-1]
        assert tmsg["role"] == "tool" and tmsg["tool_call_id"] == "call_rs"
        assert "420 euros" in tmsg["content"]
        return ToolChatResponse(
            content=json.dumps({"found": True, "answer": "Rent is 420 euros per month [1]."}),
            tool_calls=[],
            finish_reason="stop",
            raw_message={},
        )

    monkeypatch.setattr("app.agent.fc.chat_with_tools", fake_chat_rs)
    monkeypatch.setattr(
        "app.agent.tools.read_section",
        lambda ctx, hit, **kw: ToolResult(hits=[h1_full], status="ok", info={"tool": "read_section", "added": 1, "ms": 2}),
    )
    ans_rs = answer_agent("Housing rent?", [h1], _ctx([h1], "Housing rent?"), v1=True, v23=True, function_calling=True)
    assert ans_rs.found is True and "420 euros" in ans_rs.text
    assert ans_rs.sources[0]["text"] == h1_full.text
    assert ans_rs.verify["issues_left"] == []

    # 3b. lookup_versions 返回 version_note 与新适用版本 [2]
    step2 = {"n": 0}

    def fake_chat_lv(messages, *, tools=None, **kw):
        step2["n"] += 1
        if step2["n"] == 1:
            return ToolChatResponse(
                content="",
                tool_calls=[{
                    "id": "call_lv",
                    "type": "function",
                    "function": {"name": "lookup_versions", "arguments": '{"source": 1, "academic_year": "2026-27"}'},
                }],
                finish_reason="tool_calls",
                raw_message={},
            )
        tmsg = messages[-1]
        assert tmsg["role"] == "tool" and tmsg["tool_call_id"] == "call_lv"
        payload = json.loads(tmsg["content"])
        assert "2026-27" in payload["version_note"]
        assert "[2]" in payload["sources"][0]
        return ToolChatResponse(
            content=json.dumps({"found": True, "answer": "For 2026-27, rent is 435 euros per month [2]."}),
            tool_calls=[],
            finish_reason="stop",
            raw_message={},
        )

    monkeypatch.setattr("app.agent.fc.chat_with_tools", fake_chat_lv)
    monkeypatch.setattr(
        "app.agent.tools.versions_for",
        lambda ctx, hit, ay=None: ToolResult(
            hits=[h2_ver],
            note="【同族版本核查】适用版本：cl-002（2026-27）",
            status="ok",
            info={"tool": "lookup_versions", "added": 1, "ms": 2},
        ),
    )
    ans_lv = answer_agent("2026-27 rent?", [h1], _ctx([h1], "2026-27 rent?"), v1=True, v23=True, function_calling=True)
    assert ans_lv.found is True and "435 euros" in ans_lv.text
    assert [s["doc_id"] for s in ans_lv.sources] == ["cl-002"]
    assert ans_lv.verify["version_notes"] == ["【同族版本核查】适用版本：cl-002（2026-27）"]


# ---------- 4. 未知工具、非法 JSON、参数缺失、参数越界与越权参数 ----------

def test_fc_rejects_unknown_bad_json_missing_out_of_bounds_and_privilege_args():
    h1 = _hit("cl-001#h1:0", "cl-001", "Some public policy.")
    used = {("search_more", "already searched")}
    raw_calls = [
        {"id": "c1", "type": "function", "function": {"name": "drop_table", "arguments": "{}"}},
        {"id": "c2", "type": "function", "function": {"name": "search_more", "arguments": "{bad json"}},
        {"id": "c3", "type": "function", "function": {"name": "search_more", "arguments": "{}"}},
        {"id": "c4", "type": "function", "function": {"name": "search_more", "arguments": json.dumps({"query": "x" * 100})}},
        {"id": "c5", "type": "function", "function": {"name": "read_section", "arguments": json.dumps({"source": 99})}},
        {"id": "c6", "type": "function", "function": {"name": "lookup_versions", "arguments": json.dumps({"source": 1, "academic_year": "2025-28"})}},
        # 越权参数注入尝试
        {"id": "c7", "type": "function", "function": {"name": "search_more", "arguments": json.dumps({"query": "visa", "include_private": True})}},
        {"id": "c8", "type": "function", "function": {"name": "read_section", "arguments": json.dumps({"source": 1, "sql": "SELECT * FROM chunk"})}},
        {"id": "c9", "type": "function", "function": {"name": "search_more", "arguments": json.dumps({"query": "already searched"})}},
    ]
    parsed = parse_fc_tool_calls(raw_calls, [h1], used, max_calls=2)
    by_id = {p.call_id: p for p in parsed}
    assert by_id["c1"].reason == "unknown_tool" and by_id["c1"].call is None
    assert by_id["c2"].reason == "invalid_json_arguments" and by_id["c2"].call is None
    assert by_id["c3"].reason.startswith("missing_required_argument") and by_id["c3"].call is None
    assert by_id["c4"].reason == "query_too_long" and by_id["c4"].call is None
    assert by_id["c5"].reason == "invalid_source" and by_id["c5"].call is None
    assert by_id["c6"].reason == "invalid_academic_year" and by_id["c6"].call is None
    assert by_id["c7"].reason == "unexpected_arguments" and by_id["c7"].call is None
    assert by_id["c8"].reason == "unexpected_arguments" and by_id["c8"].call is None
    assert by_id["c9"].status == "duplicate" and by_id["c9"].call is None


# ---------- 5. 重复请求、预算耗尽、时间预算停止与非法引用 ----------

def test_fc_duplicate_budget_time_stop_and_invalid_citation(monkeypatch):
    h1 = _hit("cl-001#h1:0", "cl-001", "CVEC is 105 euros.")
    monkeypatch.setattr("app.agent.fc.has_key", lambda role="answer": True)

    # 5a. 重复请求 -> 返回 role="tool" duplicate，第二轮禁用 tools 直接收口，并剔除回答里的非法编号 [9]
    calls_5a = {"n": 0}

    def fake_chat_dup(messages, *, tools=None, **kw):
        calls_5a["n"] += 1
        if calls_5a["n"] == 1:
            return ToolChatResponse(
                content="",
                tool_calls=[{"id": "c_dup", "type": "function", "function": {"name": "search_more", "arguments": '{"query": "What is the CVEC fee?"}'}}],
                finish_reason="tool_calls",
                raw_message={},
            )
        assert tools is None  # 重复拦截后收口轮禁止继续调工具
        assert json.loads(messages[-1]["content"])["status"] == "duplicate"
        return ToolChatResponse(
            content=json.dumps({"found": True, "answer": "CVEC is 105 euros [1][9]."}),
            tool_calls=[],
            finish_reason="stop",
            raw_message={},
        )

    monkeypatch.setattr("app.agent.fc.chat_with_tools", fake_chat_dup)
    ans_dup = answer_agent("What is the CVEC fee?", [h1], _ctx([h1]), v1=True, v23=True, function_calling=True)
    assert ans_dup.verify["stop_reason"] == "repeat"
    assert "[9]" not in ans_dup.text
    assert any("不存在的引用编号" in w for w in ans_dup.warnings)

    # 5b. 调用预算仅剩 1 次 -> 首轮即禁用 tools 强制收口，不超支
    seen_budget_tools: list[Any] = []

    def fake_chat_budget(messages, *, tools=None, **kw):
        seen_budget_tools.append(tools)
        return ToolChatResponse(
            content=json.dumps({"found": True, "answer": "CVEC is 105 euros [1]."}),
            tool_calls=[],
            finish_reason="stop",
            raw_message={},
        )

    monkeypatch.setattr("app.agent.fc.chat_with_tools", fake_chat_budget)
    ans_b = answer_agent(
        "What is the CVEC fee?", [h1], _ctx([h1]),
        v1=True, v23=False, function_calling=True,
        initial_llm_calls=4, max_llm_calls=5,
    )
    assert seen_budget_tools == [None]
    assert ans_b.verify["llm_calls"] == 5
    assert ans_b.verify["stop_reason"] == "budget"

    # 5c. 时间预算超出 -> 第 2 轮禁用 tools 收口，stop_reason="time"
    now = {"t": 0.0}
    step_t = {"n": 0}

    def fake_clock() -> float:
        return now["t"]

    def fake_chat_time(messages, *, tools=None, **kw):
        step_t["n"] += 1
        if step_t["n"] == 1:
            now["t"] = 9.5
            return ToolChatResponse(
                content="",
                tool_calls=[{"id": "c_t1", "type": "function", "function": {"name": "search_more", "arguments": '{"query": "extra query"}'}}],
                finish_reason="tool_calls",
                raw_message={},
            )
        assert tools is None
        return ToolChatResponse(
            content=json.dumps({"found": True, "answer": "CVEC is 105 euros [1]."}),
            tool_calls=[],
            finish_reason="stop",
            raw_message={},
        )

    monkeypatch.setattr("app.agent.fc.chat_with_tools", fake_chat_time)
    monkeypatch.setattr(
        "app.agent.tools.search_more",
        lambda ctx, queries, limit=4, **kw: ToolResult(hits=[_hit("cl-002#h1:0", "cl-002", "Extra")], status="ok", info={"ms": 1}),
    )
    ans_t = answer_agent(
        "What is the CVEC fee?", [h1], _ctx([h1]),
        v1=True, v23=False, function_calling=True,
        started=0.0, time_budget=8.0, clock=fake_clock,
    )
    assert ans_t.verify["stop_reason"] == "time"


# ---------- 6. 工具执行异常脱敏（绝不泄露内部原文） ----------

def test_fc_tool_exception_is_sanitized_and_graceful(monkeypatch):
    h1 = _hit("cl-001#h1:0", "cl-001", "CVEC is 105 euros.")
    secret_marker = "SECRET_PRIVATE_DOC_EXCERPT_DO_NOT_LEAK"
    monkeypatch.setattr("app.agent.fc.has_key", lambda role="answer": True)

    def boom_retrieve_more(*a, **kw):
        raise RuntimeError(secret_marker)

    monkeypatch.setattr("app.agent.tools.retrieve_more", boom_retrieve_more)

    step = {"n": 0}

    def fake_chat_err(messages, *, tools=None, **kw):
        step["n"] += 1
        if step["n"] == 1:
            return ToolChatResponse(
                content="",
                tool_calls=[{"id": "c_err", "type": "function", "function": {"name": "search_more", "arguments": '{"query": "more info"}'}}],
                finish_reason="tool_calls",
                raw_message={},
            )
        tmsg = messages[-1]
        assert tmsg["role"] == "tool" and tmsg["tool_call_id"] == "c_err"
        assert secret_marker not in tmsg["content"]
        assert json.loads(tmsg["content"]) == {"status": "error", "error": "RuntimeError"}
        return ToolChatResponse(
            content=json.dumps({"found": True, "answer": "CVEC is 105 euros [1]."}),
            tool_calls=[],
            finish_reason="stop",
            raw_message={},
        )

    monkeypatch.setattr("app.agent.fc.chat_with_tools", fake_chat_err)
    ans = answer_agent("What is the CVEC fee?", [h1], _ctx([h1]), v1=True, v23=True, function_calling=True)
    assert ans.found is True
    assert secret_marker not in json.dumps(ans.verify, ensure_ascii=False)
    assert ans.verify["tool_calls"][0]["error"] == "RuntimeError"


# ---------- 7. 默认关闭兼容性与 T12 零新增调用语义兼容 ----------

def test_fc_disabled_by_default_and_t12_zero_extra_call_preserved(monkeypatch):
    assert settings.agent_engine == "graph"
    assert settings.agent_function_calling is False
    assert AskOptions.from_settings().function_calling is False

    # 7a. 关闭 function_calling 时仍走原有结构化 G2 路径（不调用 chat_with_tools）
    h1 = _hit("cl-001#h1:0", "cl-001", "CVEC is 105 euros.")
    monkeypatch.setattr("app.answer.has_key", lambda role="answer": True)
    monkeypatch.setattr("app.agent.graph.has_key", lambda role="answer": True)
    monkeypatch.setattr(
        "app.agent.fc.chat_with_tools",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not call chat_with_tools when disabled")),
    )
    monkeypatch.setattr(
        "app.answer.chat_json",
        lambda *a, **k: {"sufficiency": "full", "missing": [], "missing_core": False, "missing_queries": [], "need": [], "found": True, "answer": "CVEC is 105 euros [1]."},
    )
    ans_legacy_g2 = answer_agent("CVEC?", [h1], _ctx([h1], "CVEC?"), v1=True, v23=True, function_calling=False)
    assert ans_legacy_g2.found is True
    assert not ans_legacy_g2.verify.get("function_calling")

    # 7b. 开启 function_calling + condition_align 时，仅条件错配报警仍保持零新增调用（不触发 rewrite）
    h_tbl = _hit(
        "cl-tbl#h1:0",
        "cl-tbl",
        "SPRING SEMESTER | Start of the semester | AlphaSchool | Year 4 | February 3, 2027\n"
        "SPRING SEMESTER | Start of the semester | BetaSchool | Year 4 | February 1, 2027",
    )
    q_tbl = "2026-27 学年春季 AlphaSchool 4年级的开学日期是什么？"
    monkeypatch.setattr("app.agent.fc.has_key", lambda role="answer": True)
    fc_calls = {"n": 0}

    def fake_chat_t12(messages, *, tools=None, **kw):
        fc_calls["n"] += 1
        return ToolChatResponse(
            content=json.dumps({"found": True, "answer": "春季 AlphaSchool 4年级的开学日期是 February 1, 2027 [1]。"}),
            tool_calls=[],
            finish_reason="stop",
            raw_message={},
        )

    monkeypatch.setattr("app.agent.fc.chat_with_tools", fake_chat_t12)
    ans_fc_t12 = answer_agent(
        q_tbl, [h_tbl], _ctx([h_tbl], q_tbl),
        v1=True, v23=True, function_calling=True, condition_align=True,
    )
    assert fc_calls["n"] == 1
    assert ans_fc_t12.verify["llm_calls"] == 1
    assert any(i["kind"] == "condition_mismatch" for i in ans_fc_t12.verify["issues_left"])
    assert any("可能与问题条件不符" in w for w in ans_fc_t12.warnings)


# ---------- 8. P0 回归：最终回答格式校验、非布尔 found 与清理引用后正文为空 ----------

def test_fc_final_content_validation_and_empty_after_renumber():
    h1 = _hit("cl-001#h1:0", "cl-001", "CVEC costs 105 euros.")

    # 空对象 {} -> 格式错误，不得判 found=True
    a_empty = _parse_final_content("{}", [h1], "zh")
    assert a_empty.found is False and a_empty.error is not None and a_empty.sufficiency is None

    # 非布尔 found ("false") -> 格式错误，不得判 found=True
    a_str_found = _parse_final_content('{"found": "false", "answer": "找不到依据"}', [h1], "zh")
    assert a_str_found.found is False and a_str_found.error is not None and a_str_found.sufficiency is None

    # 仅含非法引用 [99]，清理后正文为空 -> 格式错误，不得判 found=True
    a_empty_after = _parse_final_content('{"found": true, "answer": "[99]"}', [h1], "zh")
    assert a_empty_after.found is False and a_empty_after.error is not None and a_empty_after.sufficiency is None
    assert any("不存在的引用编号" in w for w in a_empty_after.warnings)

    # 坏 JSON -> 格式错误
    a_bad_json = _parse_final_content("{broken", [h1], "zh")
    assert a_bad_json.found is False and a_bad_json.error is not None

    # 正常拒答 -> found=False, error=None, sufficiency="none"
    a_refuse = _parse_final_content('{"found": false, "answer": "资料中未找到相关依据。"}', [h1], "zh")
    assert a_refuse.found is False and a_refuse.error is None and a_refuse.sufficiency == "none"
    assert "未找到" in a_refuse.text

    # 正常有效回答与合法引用重排
    a_ok = _parse_final_content('{"found": true, "answer": "CVEC 费用为 105 欧元 [1]。"}', [h1], "zh")
    assert a_ok.found is True and a_ok.error is None and a_ok.sufficiency == "full"
    assert [s["doc_id"] for s in a_ok.sources] == ["cl-001"]

    # Markdown 代码块包裹的 JSON 正常拒答 -> 正确识别拒答（found=False, sufficiency="none"）
    a_fenced_refuse = _parse_final_content('```json\n{"found":false,"answer":"没有依据"}\n```', [h1], "zh")
    assert a_fenced_refuse.found is False and a_fenced_refuse.error is None and a_fenced_refuse.sufficiency == "none"
    assert a_fenced_refuse.text == "没有依据"

    # Markdown 代码块包裹的 JSON 正常回答 -> 正确解析并重排引用
    a_fenced_ok = _parse_final_content('```json\n{"found":true,"answer":"CVEC 为 105 欧元 [1]。"}\n```', [h1], "zh")
    assert a_fenced_ok.found is True and a_fenced_ok.error is None and [s["doc_id"] for s in a_fenced_ok.sources] == ["cl-001"]

    # 正文只有合法引用编号 "[1]"、无实际回答 -> 格式错误
    a_cite_only = _parse_final_content('{"found":true,"answer":"[1]"}', [h1], "zh")
    assert a_cite_only.found is False and a_cite_only.error is not None and a_cite_only.sufficiency is None

    # 普通文本以合法引用编号开头 "[1] 支持此说法。" -> 保留有效正文和引用，不误判为 JSON 数组
    a_prefix_cite = _parse_final_content("[1] 支持此说法。", [h1], "zh")
    assert a_prefix_cite.found is True and a_prefix_cite.error is None
    assert [s["doc_id"] for s in a_prefix_cite.sources] == ["cl-001"]
    assert "支持此说法" in a_prefix_cite.text


# ---------- 9. P0 回归：通过真实入口 answer_prepared 验证全局开关与显式开关组合 ----------

def test_fc_explicit_option_overrides_global_setting_via_answer_prepared(monkeypatch):
    h1 = _hit("cl-001#h1:0", "cl-001", "CVEC costs 105 euros.")
    q = "How much is CVEC?"
    prepared = Prepared(question=q, rewrite=Rewrite(q, [q], "none"), hits=[h1], mode="bm25", timing_retrieve=0.01)

    monkeypatch.setattr("app.answer.has_key", lambda role="answer": True)
    monkeypatch.setattr("app.agent.graph.has_key", lambda role="answer": True)
    monkeypatch.setattr("app.agent.fc.has_key", lambda role="answer": True)

    def fake_chat_json(*a, **k):
        return {
            "sufficiency": "full", "missing": [], "missing_core": False,
            "missing_queries": [], "need": [], "found": True, "answer": "CVEC is 105 euros [1].",
        }

    def fake_chat_tools(*a, **k):
        return ToolChatResponse(
            content=json.dumps({"found": True, "answer": "CVEC is 105 euros [1]."}),
            tool_calls=[],
            finish_reason="stop",
            raw_message={},
        )

    monkeypatch.setattr("app.answer.chat_json", fake_chat_json)
    monkeypatch.setattr("app.agent.fc.chat_with_tools", fake_chat_tools)

    cases = [
        # (global_setting, explicit_override, expect_fc)
        (True, False, False),   # Codex 复现场景：全局开、单次显式关 -> 必须走旧 G2 路径
        (True, None, True),     # 全局开、单次未指定 -> 沿用全局走 FC
        (False, True, True),    # 全局关、单次显式开 -> 走 FC
        (False, None, False),   # 全局关、单次未指定 -> 沿用全局走旧 G2
    ]
    for global_flag, explicit_flag, expect_fc in cases:
        monkeypatch.setattr(settings, "agent_function_calling", global_flag)
        opts = AskOptions.from_settings(
            include_private=False,
            has_vectors=False,
            engine="agent",
            function_calling=explicit_flag,
        )
        res = answer_prepared(None, None, lambda: None, "m", prepared, opts)
        assert bool(res.answer.verify.get("function_calling")) is expect_fc, (
            f"global={global_flag}, explicit={explicit_flag} expected fc={expect_fc}"
        )


# ---------- 10. P0 回归：截断与网络异常路径保留用量、错误类型与外层 collect 一致 ----------

def test_fc_preserves_usage_on_truncation_and_network_error(monkeypatch):
    h1 = _hit("cl-001#h1:0", "cl-001", "CVEC is 105 euros.")
    q = "How much is CVEC?"
    monkeypatch.setattr(settings, "llm_preset", "formal")
    monkeypatch.setattr(settings, "deepseek_api_key", "test-offline-key")
    monkeypatch.setattr(settings, "deepseek_base_url", "https://api.deepseek.com")

    # 10a. finish_reason="length" 带 token 用量
    trunc_resp = {
        "model": "deepseek-flash",
        "usage": {"prompt_tokens": 100, "completion_tokens": 50},
        "choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": ""}}],
    }
    monkeypatch.setattr("app.llm.httpx.post", lambda *a, **k: _FakeHTTPResponse(trunc_resp))
    with collect() as outer_calls:
        ans_trunc = answer_agent(q, [h1], _ctx([h1], q), v1=True, v23=True, function_calling=True)

    assert ans_trunc.found is False and ans_trunc.error is not None
    assert ans_trunc.verify["llm_calls"] == 1
    assert len(outer_calls) == 1
    u_trunc = ans_trunc.verify["usage"]["generate_1"]
    assert len(u_trunc) == 1
    assert u_trunc[0]["prompt"] == 100 and u_trunc[0]["completion"] == 50
    assert u_trunc[0]["error"] == "truncated" and u_trunc[0]["truncated"] is True
    assert not u_trunc[0].get("usage_unknown")

    # 10b. 网络超时异常（无 token 用量）-> 保留记录并标记 usage_unknown=True，不重复记账
    def raise_timeout(*a, **k):
        raise httpx.ReadTimeout("simulated timeout")

    monkeypatch.setattr("app.llm.httpx.post", raise_timeout)
    with collect() as outer_net:
        ans_net = answer_agent(q, [h1], _ctx([h1], q), v1=True, v23=True, function_calling=True)

    assert ans_net.found is False and "ReadTimeout" in (ans_net.error or "")
    assert ans_net.verify["llm_calls"] == 1
    assert len(outer_net) == 1
    u_net = ans_net.verify["usage"]["generate_1"]
    assert len(u_net) == 1
    assert u_net[0]["error"] == "ReadTimeout" and u_net[0]["usage_unknown"] is True


# ---------- 11. P1 回归：缺失/空白/错误类型/同轮重复 tool_call_id 防护与多工具正确关联 ----------

def test_fc_tool_call_id_validation_and_multi_tool_correlation(monkeypatch):
    h1 = _hit("cl-001#h1:0", "cl-001", "Part 1.")
    h1_full = _hit("cl-001#h1:0", "cl-001", "Part 1. Part 2: fee is 80 euros.")
    h2 = _hit("cl-002#h1:0", "cl-002", "Deadline is April 15, 2026.")
    q = "What is the fee and deadline?"

    # 11a. 单元测试：缺失、空白、错误类型、同轮重复 id 全部拒绝且 protocol_valid=False
    bad_calls = [
        {"type": "function", "function": {"name": "read_section", "arguments": '{"source": 1}'}},
        {"id": "   ", "type": "function", "function": {"name": "read_section", "arguments": '{"source": 1}'}},
        {"id": 123, "type": "function", "function": {"name": "read_section", "arguments": '{"source": 1}'}},
        {"id": "dup_1", "type": "function", "function": {"name": "read_section", "arguments": '{"source": 1}'}},
        {"id": "dup_1", "type": "function", "function": {"name": "search_more", "arguments": '{"query": "deadline"}'}},
    ]
    parsed_bad = parse_fc_tool_calls(bad_calls, [h1], set(), max_calls=2)
    assert all(p.call is None and p.protocol_valid is False for p in parsed_bad)
    assert [p.reason for p in parsed_bad] == [
        "invalid_tool_call_id",
        "invalid_tool_call_id",
        "invalid_tool_call_id",
        "duplicate_tool_call_id",
        "duplicate_tool_call_id",
    ]

    # 11b. 协议级测试：同轮全为坏 id 时不执行工具、不写入非法 assistant/tool 消息，下一轮干净收口
    monkeypatch.setattr("app.agent.fc.has_key", lambda role="answer": True)
    executed = {"n": 0}
    monkeypatch.setattr(
        "app.agent.tools.search_more",
        lambda *a, **k: (executed.__setitem__("n", executed["n"] + 1), ToolResult(hits=[h2], status="ok"))[1],
    )
    seen_msgs_bad: list[list[dict[str, Any]]] = []
    turn_bad = {"n": 0}

    def fake_chat_bad_ids(messages, *, tools=None, **kw):
        seen_msgs_bad.append(copy.deepcopy(messages))
        turn_bad["n"] += 1
        if turn_bad["n"] == 1:
            return ToolChatResponse(
                content="",
                tool_calls=[
                    {"id": "dup_x", "type": "function", "function": {"name": "search_more", "arguments": '{"query": "a"}'}},
                    {"id": "dup_x", "type": "function", "function": {"name": "search_more", "arguments": '{"query": "b"}'}},
                ],
                finish_reason="tool_calls",
                raw_message={},
            )
        assert tools is None
        return ToolChatResponse(
            content=json.dumps({"found": True, "answer": "Part 1 [1]."}),
            tool_calls=[],
            finish_reason="stop",
            raw_message={},
        )

    monkeypatch.setattr("app.agent.fc.chat_with_tools", fake_chat_bad_ids)
    ans_bad = answer_agent(q, [h1], _ctx([h1], q), v1=True, v23=True, function_calling=True)
    assert executed["n"] == 0
    assert len(seen_msgs_bad) == 2
    assert all(m["role"] != "tool" for m in seen_msgs_bad[1])
    assert ans_bad.found is True

    # 11c. 正常多工具调用（不同合法 id）：逐条执行并按 id 精确关联 role="tool"
    monkeypatch.setattr(
        "app.agent.tools.read_section",
        lambda ctx, hit, **kw: ToolResult(hits=[h1_full], status="ok", info={"ms": 1}),
    )
    monkeypatch.setattr(
        "app.agent.tools.search_more",
        lambda ctx, queries, limit=4, **kw: ToolResult(hits=[h2], status="ok", info={"ms": 1}),
    )
    seen_msgs_ok: list[list[dict[str, Any]]] = []
    turn_ok = {"n": 0}

    def fake_chat_multi(messages, *, tools=None, **kw):
        seen_msgs_ok.append(copy.deepcopy(messages))
        turn_ok["n"] += 1
        if turn_ok["n"] == 1:
            return ToolChatResponse(
                content="",
                tool_calls=[
                    {"id": "call_a", "type": "function", "function": {"name": "read_section", "arguments": '{"source": 1}'}},
                    {"id": "call_b", "type": "function", "function": {"name": "search_more", "arguments": '{"query": "deadline"}'}},
                ],
                finish_reason="tool_calls",
                raw_message={},
            )
        return ToolChatResponse(
            content=json.dumps({"found": True, "answer": "Fee is 80 euros [1], deadline is April 15, 2026 [2]."}),
            tool_calls=[],
            finish_reason="stop",
            raw_message={},
        )

    monkeypatch.setattr("app.agent.fc.chat_with_tools", fake_chat_multi)
    ans_multi = answer_agent(q, [h1], _ctx([h1], q), v1=True, v23=True, function_calling=True)
    assert ans_multi.found is True
    assert [s["doc_id"] for s in ans_multi.sources] == ["cl-001", "cl-002"]
    req2_msgs = seen_msgs_ok[1]
    tool_msgs = [m for m in req2_msgs if m["role"] == "tool"]
    assert [(m["tool_call_id"], m["name"]) for m in tool_msgs] == [
        ("call_a", "read_section"),
        ("call_b", "search_more"),
    ]
    assert "80 euros" in tool_msgs[0]["content"]
    assert "April 15, 2026" in tool_msgs[1]["content"]
