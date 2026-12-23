"""可选 MCP 集成。uv run --extra mcp pytest tests/test_mcp_server.py"""
import asyncio
import sys

import pytest

pytest.importorskip("mcp")
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.shared.memory import create_connected_server_and_client_session

from app import mcp_server as service
from app.agent.tools import ToolResult
from app.retrieval.hits import Hit


def hit(text="Public evidence", access="public"):
    return Hit(chunk_id="a", score=1.0, text=text, lang="en", doc_id="doc", title="Guide",
               path=["Start"], page=1, version=None, effective_from=None, validity="current",
               access=access, source_url="", section_id="section")


def test_stdio_start_and_discovery_without_database_or_keys():
    async def scenario():
        params = StdioServerParameters(
            command=sys.executable, args=["-m", "app.mcp_server"],
            env={"DATABASE_URL": "", "QWEN_API_KEY": "", "DEEPSEEK_API_KEY": ""},
        )
        async with stdio_client(params) as streams, ClientSession(*streams) as client:
            await client.initialize()
            tools = (await client.list_tools()).tools
            assert {t.name for t in tools} == {"search_more", "read_section", "lookup_versions"}
            assert all(t.annotations.readOnlyHint and not t.inputSchema["additionalProperties"] for t in tools)
            bad = await client.call_tool("read_section", {"source": "0" * 32})
            assert bad.isError and bad.content[0].text == "invalid_source"

    asyncio.run(asyncio.wait_for(scenario(), timeout=20))


def test_protocol_roundtrip_and_rejected_parameters():
    calls = []

    def backend(question, call):
        calls.append(call)
        if call.tool == "search_more":
            return ToolResult(hits=[hit()])
        assert question == "public guide" and call.hit.text == "Public evidence"
        if call.tool == "read_section":
            return ToolResult(hits=[hit("Expanded section")])
        return ToolResult(note=call.academic_year)

    async def scenario():
        session = service.ToolSession(backend)
        async with create_connected_server_and_client_session(service.make_server(session)) as client:
            result = await client.call_tool("search_more", {"query": "public guide"})
            source = result.structuredContent["sources"][0]["source"]
            section, versions = await asyncio.gather(
                client.call_tool("read_section", {"source": source}),
                client.call_tool("lookup_versions", {"source": source, "academic_year": "2025-26"}),
            )
            assert section.structuredContent["sources"][0]["text"] == "Expanded section"
            assert versions.structuredContent["version_note"] == "2025-26"
            for name, args in [
                ("write", {}), ("stop", {}), ("search_more", {"query": " "}),
                ("search_more", {"query": "x", "include_private": True}),
                ("search_more", {"query": "x", "sql": "hidden_input"}),
                ("read_section", {"source": source, "path": "hidden_input"}),
                ("read_section", {"source": 1}), ("read_section", {"doc_id": "hidden_input"}),
                ("lookup_versions", {"source": source, "academic_year": "2025-28"}),
            ]:
                rejected = await client.call_tool(name, args)
                assert rejected.isError and "hidden_input" not in str(rejected)
            assert len(calls) == 3
            with pytest.raises(ValueError, match="invalid_source"):
                service.ToolSession(backend).invoke("read_section", {"source": source})

    asyncio.run(scenario())


def test_stale_reference_and_budget(monkeypatch):
    monkeypatch.setattr(service, "MAX_REFS", 1)
    session = service.ToolSession(lambda q, c: ToolResult(hits=[hit()]))
    session.remaining = 3
    ref = session.invoke("search_more", {"query": "a"})["sources"][0]["source"]
    session.invoke("search_more", {"query": "b"})
    with pytest.raises(ValueError, match="invalid_source"):
        session.invoke("read_section", {"source": ref})
    with pytest.raises(ValueError, match="budget_exhausted"):
        session.invoke("search_more", {"query": "c"})


def test_fail_closed_and_redact_errors():
    def backend(question, call):
        if question == "mixed":
            return ToolResult(hits=[hit(), hit("sensitive", "private")])
        raise RuntimeError("sensitive")

    async def scenario():
        session = service.ToolSession(backend)
        async with create_connected_server_and_client_session(service.make_server(session)) as client:
            for q in ("mixed", "failure"):
                error = await client.call_tool("search_more", {"query": q})
                assert error.isError and error.content[0].text == "tool_failed"
                assert "sensitive" not in str(error) and not session.refs

    asyncio.run(scenario())


def test_public_database_boundary(monkeypatch):
    from contextlib import contextmanager
    from app.config import settings

    monkeypatch.setattr(settings, "include_private", True)
    seen = []

    class Connection:
        def execute(self, sql):
            seen.append(sql)

    @contextmanager
    def connect(url, **kwargs):
        assert "default_transaction_read_only=on" in kwargs["options"]
        yield Connection()

    def index(conn, include_private):
        assert seen == ["SET TRANSACTION READ ONLY"] and include_private is False
        return object()

    def execute(ctx, call, search_limit):
        assert not ctx.include_private and not ctx.has_vectors
        assert ctx.question == call.query and search_limit == 4
        return ToolResult(hits=[hit("merged")])

    def anchors(conn, ranked, include_private):
        assert not include_private and ranked == [("a", 1.0)]
        return [hit("anchor")]

    monkeypatch.setattr(service.psycopg, "connect", connect)
    monkeypatch.setattr(service, "build_index", index)
    monkeypatch.setattr(service, "execute_call", execute)
    monkeypatch.setattr(service, "fetch_hits", anchors)
    session = service.ToolSession(service.PublicLibrary())
    assert session.invoke("search_more", {"query": "exchange"})["sources"][0]["text"] == "anchor"
