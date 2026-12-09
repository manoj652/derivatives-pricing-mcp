"""MCP server (stdio): the desk's pricing and risk tools for any MCP client (Claude Code, Claude Desktop, an
agent framework). It serves the same Toolbox as the built-in agent, so schemas, scope and policy are identical;
hedges are proposals that a head of desk approves with `derivpx approve`.

    derivpx serve                      # all books
    DERIVPX_BOOKS=EQD-1 derivpx serve  # scoped to one book

Environment: DERIVPX_HOME (default .derivpx) holds the book database and the audit log.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import mcp.types as types
from mcp.server.lowlevel import Server

from .agent import new_run_id
from .audit import AuditLog
from .store import Store
from .tools import Toolbox


def build(home: str | Path | None = None, books: list[str] | None = None) -> tuple[Server, Toolbox]:
    home = Path(home or os.environ.get("DERIVPX_HOME", ".derivpx"))
    env_books = [b.strip() for b in os.environ.get("DERIVPX_BOOKS", "").split(",") if b.strip()]
    store, audit = Store(home / "desk.db"), AuditLog(home / "audit.jsonl")
    run_id = new_run_id()
    tb = Toolbox(store, run_id, audit, books or env_books or None, maker="mcp-client")
    audit.write("mcp_session", run_id, books=sorted(tb.books))
    server: Server = Server("derivatives-pricing")

    @server.list_tools()
    async def list_tools() -> list[types.Tool]:
        return [types.Tool(name=s["name"], description=s["description"], inputSchema=s["input_schema"])
                for s in tb.schemas()]  # fmt: skip

    @server.call_tool(validate_input=False)  # pydantic in the Toolbox validates, and logs rejects
    async def call_tool(name: str, arguments: dict) -> types.CallToolResult:
        out, is_error = tb.call(name, arguments or {})
        structured = json.loads(out)
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=out)],
            structuredContent=structured if isinstance(structured, dict) else None,
            isError=is_error,
        )

    return server, tb


def main() -> None:  # pragma: no cover - exercised through the in-memory client in tests
    import anyio
    from mcp.server.stdio import stdio_server

    server, _ = build()

    async def run() -> None:
        async with stdio_server() as (r, w):
            await server.run(r, w, server.create_initialization_options())

    anyio.run(run)


if __name__ == "__main__":  # pragma: no cover
    main()
