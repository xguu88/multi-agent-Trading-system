"""MCPClient protocol and switch tests."""

from __future__ import annotations

import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mcp_server.server import mcp
from services.mcp_client import MCPClient


def test_mcp_client_calls_health_check():
    async def scenario():
        client = MCPClient(enabled=True, timeout=5.0, server=mcp)
        try:
            return await client.call_tool("health_check", {})
        finally:
            await client.close()

    result = asyncio.run(scenario())

    assert result == {"status": "ok"}


def test_mcp_client_disabled_skips_tool_call():
    client = MCPClient(enabled=False, server=mcp)

    result = asyncio.run(client.call_tool("health_check", {}))

    assert result is None
