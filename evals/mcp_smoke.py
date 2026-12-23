"""用独立客户端检测本地公开库。运行 uv run --extra mcp python -m evals.mcp_smoke。"""
import asyncio
import json
import os
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
    env = {"DEEPSEEK_API_KEY": "", "QWEN_API_KEY": "", "INCLUDE_PRIVATE": "false"}
    if os.getenv("DATABASE_URL"):
        env["DATABASE_URL"] = os.environ["DATABASE_URL"]
    params = StdioServerParameters(command=sys.executable, args=["-m", "app.mcp_server"], env=env)
    async with stdio_client(params) as streams, ClientSession(*streams) as client:
        hello = await client.initialize()
        tools = (await client.list_tools()).tools
        names = sorted(t.name for t in tools)
        if names != ["lookup_versions", "read_section", "search_more"]:
            raise RuntimeError("工具清单不符")

        async def invoke(tool, **args):
            result = await client.call_tool(tool, args)
            if result.isError or not result.structuredContent:
                raise RuntimeError(f"{tool} 调用失败")
            return result.structuredContent

        results = await invoke("search_more", query="conseil des études membres élections")
        if not results["sources"]:
            raise RuntimeError("请检查本机是否已载入公开文档")
        hit = results["sources"][0]
        section = await invoke("read_section", source=hit["source"])
        versions = await invoke("lookup_versions", source=hit["source"])
        if not versions["version_note"]:
            raise RuntimeError("未返回版本说明")
        for name, args in [
            ("search_more", {"query": "guide", "include_private": True}),
            ("read_section", {"source": "0" * 32}),
        ]:
            if not (await client.call_tool(name, args)).isError:
                raise RuntimeError("非法请求未被拒绝")
        print(json.dumps({
            "protocol": hello.protocolVersion, "tools": names, "citation": hit["citation"],
            "search_chars": len(hit["text"]), "read_status": section["status"],
            "section_chars": [len(src["text"]) for src in section["sources"]],
            "version_status": versions["status"], "rejected": 2,
        }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
