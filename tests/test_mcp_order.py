"""Direct place_order MCP tool tests."""

from __future__ import annotations

import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mcp_server.order_tools import place_order
from mcp_server.server import mcp
from mcp import Client


class FakeOrderService:
    def __init__(self):
        self.calls = []

    async def create_order(self, user_id: str, product_id: str, quantity: int, idempotency_key: str):
        self.calls.append((user_id, product_id, quantity, idempotency_key))
        return {
            "order_id": "ORD001",
            "status": "SUCCESS",
            "product_id": product_id,
            "quantity": quantity,
        }


def test_place_order_tool_delegates_to_order_service():
    service = FakeOrderService()

    result = asyncio.run(
        place_order(
            user_id="user001",
            product_id="P001",
            quantity=1,
            idempotency_key="tool-key",
            order_service=service,  # type: ignore[arg-type]
        )
    )

    assert result == {
        "order_id": "ORD001",
        "status": "SUCCESS",
        "product_id": "P001",
        "quantity": 1,
    }
    assert service.calls == [("user001", "P001", 1, "tool-key")]


def test_order_tool_is_registered_without_removing_existing_tools():
    async def list_tool_names():
        async with Client(mcp) as client:
            result = await client.list_tools()
            return {tool.name for tool in result.tools}

    names = asyncio.run(list_tool_names())

    assert {
        "health_check",
        "get_inventory_stock",
        "search_products",
        "place_order",
    }.issubset(names)
