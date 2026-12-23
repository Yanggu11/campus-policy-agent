"""校园制度公开资料的本地 MCP 服务。每个 stdio 进程服务一个客户端。"""
from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Callable
from copy import deepcopy
import secrets
import threading

import psycopg
from jsonschema import Draft202012Validator
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from app.agent.fc import FC_TOOL_SCHEMAS
from app.agent.tools import Call, ToolCtx, ToolResult, execute_call, validate_need
from app.config import settings
from app.retrieval.bm25 import build_index
from app.retrieval.hits import Hit, fetch_hits
from app.retrieval.rewrite import Rewrite

MAX_CALLS = 64
MAX_REFS = 32


def _definitions():
    descriptions = {
        "search_more": "按关键词搜索公开资料，返回带临时 source 凭据的引用。优先用原文语言检索。",
        "read_section": "用本次会话搜索返回的 source 扩读同一章节。",
        "lookup_versions": "用本次会话搜索返回的 source 核对版本，可指定学年。版本说明仅供核对。",
    }
    for schema in FC_TOOL_SCHEMAS:
        name = schema["function"]["name"]
        params = deepcopy(schema["function"]["parameters"])
        if "source" in params["properties"]:
            params["properties"]["source"] = {
                "type": "string", "pattern": "^[a-f0-9]{32}$",
                "description": "本会话公开检索结果中的 source",
            }
        yield types.Tool(
            name=name, description=descriptions[name], inputSchema=params,
            annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False),
        )


TOOLS = list(_definitions())
VALIDATORS = {t.name: Draft202012Validator(t.inputSchema) for t in TOOLS}


class PublicLibrary:
    def __init__(self):
        self.index = None

    def __call__(self, question: str, call: Call) -> ToolResult:
        # 一次调用一笔只读事务。只在需要时建索引，工具发现不依赖数据库。
        with psycopg.connect(
            settings.database_url, connect_timeout=4,
            options="-c default_transaction_read_only=on -c statement_timeout=10000",
        ) as conn:
            conn.execute("SET TRANSACTION READ ONLY")
            if self.index is None:
                self.index = build_index(conn, include_private=False)
            ctx = ToolCtx(
                conn=conn, index=self.index, get_embedder=lambda: None,
                model=settings.embedding_model, question=question, rewrite=Rewrite(question),
                context=[call.hit] if call.hit else [], include_private=False,
                has_vectors=False, versions=True,
            )
            result = execute_call(ctx, call, search_limit=4)
            if call.tool == "search_more" and result.hits:
                # 问答检索会合并同节片段。MCP 搜索先返回命中块，客户端可再按需扩读。
                anchors = [(h.chunk_id, h.score) for h in result.hits]
                result.hits = fetch_hits(conn, anchors, include_private=False)
                if not result.hits:
                    result.status = "no_new"
            return result


class ToolSession:
    def __init__(self, execute: Callable[[str, Call], ToolResult]):
        self.execute = execute
        self.refs: OrderedDict[str, tuple[str, Hit]] = OrderedDict()
        self.remaining = MAX_CALLS
        self.lock = threading.Lock()

    def invoke(self, name: str, arguments: dict) -> dict:
        with self.lock:
            if not self.remaining:
                raise ValueError("budget_exhausted")
            self.remaining -= 1
            if name not in VALIDATORS or not VALIDATORS[name].is_valid(arguments):
                raise ValueError("invalid_request")
            args = dict(arguments)
            context = []
            if name == "search_more":
                question = args["query"].strip()
            else:
                ref = self.refs.get(args["source"])
                if ref is None:
                    raise ValueError("invalid_source")
                question, hit = ref
                context = [hit]
                args["source"] = 1
            calls, _ = validate_need([{"tool": name, **args}], context, set(), max_calls=1)
            if not calls:
                raise ValueError("invalid_arguments")
            result = self.execute(question, calls[0])
            if result.status not in ("ok", "no_new") or any(h.access != "public" for h in result.hits):
                raise RuntimeError("tool_failed")
            sources = []
            for hit in result.hits:
                token = secrets.token_hex(16)
                self.refs[token] = (question, hit)
                if len(self.refs) > MAX_REFS:
                    self.refs.popitem(last=False)
                sources.append({"source": token, "citation": hit.citation, "text": hit.text})
            return {"status": result.status, "sources": sources, "version_note": result.note or "",
                    "needs_clarification": result.needs_clarification, "remaining_calls": self.remaining}


def make_server(session: ToolSession) -> Server:
    server = Server("campus-policy-public")

    @server.list_tools()
    async def list_tools():
        return TOOLS

    @server.call_tool(validate_input=False)
    async def call_tool(name: str, arguments: dict):
        # 在本地统一校验，错误响应不回显输入、连接地址和数据库异常。
        try:
            return await asyncio.to_thread(session.invoke, name, arguments)
        except ValueError as exc:
            code = str(exc)
            if code not in {"invalid_request", "invalid_source", "invalid_arguments", "budget_exhausted"}:
                code = "tool_failed"
        except Exception:
            code = "tool_failed"
        return types.CallToolResult(isError=True, content=[types.TextContent(type="text", text=code)])

    return server


async def main():
    server = make_server(ToolSession(PublicLibrary()))
    async with stdio_server() as streams:
        await server.run(*streams, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
