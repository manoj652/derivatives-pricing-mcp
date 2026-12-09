"""Start `derivpx serve` as a subprocess and talk to it over stdio with the MCP Python client."""

import asyncio
import json
import os
import sys
import tempfile

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main() -> None:
    home = tempfile.mkdtemp()
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "derivpx.cli", "serve"],
        env={**os.environ, "DERIVPX_HOME": home, "DERIVPX_BOOKS": "EQD-1"},
    )
    async with stdio_client(params) as (r, w), ClientSession(r, w) as s:
        await s.initialize()
        tools = [t.name for t in (await s.list_tools()).tools]
        price = await s.call_tool(
            "price_option", {"underlying": "ORION", "kind": "call", "strike": 105, "expiry": "6M"}
        )
        scope = await s.call_tool("book_risk", {"book": "EQD-2"})
    p = json.loads(price.content[0].text)
    assert not price.isError and p["price"] > 0, price
    assert scope.isError and "POL-SCOPE" in scope.content[0].text, scope
    print("## MCP stdio smoke test\n")
    print(f"- tools: {', '.join(tools)}")
    print(f"- price_option ORION 6M 105 call: {p['price']:.4f} ({p['model']})")
    print("- book_risk EQD-2 from an EQD-1-scoped client: refused (POL-SCOPE)")


if __name__ == "__main__":
    asyncio.run(main())
