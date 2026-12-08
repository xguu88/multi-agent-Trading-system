"""Direct tests for product MCP tool behavior and server registration."""

from __future__ import annotations

import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mcp_server.product_tools import search_products
from mcp_server.server import mcp
from mcp import Client
from models.schemas import Product


class FakeProductRepository:
    async def get_products(self) -> list[Product]:
        return [
            Product(
                product_id="P001",
                name="Phone",
                category="手机",
                price=5000,
                stock=100,
            ),
            Product(
                product_id="P002",
                name="Headphones",
                category="耳机",
                price=1000,
                stock=50,
            ),
        ]


def test_search_products_returns_product_schema_data():
    products = asyncio.run(
        search_products(repository=FakeProductRepository())  # type: ignore[arg-type]
    )

    assert [product["product_id"] for product in products] == ["P001", "P002"]
    assert products[0]["stock"] == 100


def test_search_products_filters_category_and_max_price():
    products = asyncio.run(
        search_products(
            category="耳机",
            max_price=1500,
            repository=FakeProductRepository(),  # type: ignore[arg-type]
        )
    )

    assert [product["product_id"] for product in products] == ["P002"]


def test_server_registers_required_tools():
    tools = asyncio.run(mcp.list_tools())
    tool_names = {tool.name for tool in tools}

    assert {"health_check", "get_inventory_stock", "search_products"} <= tool_names


def test_mcp_protocol_calls_health_check():
    async def scenario():
        async with Client(mcp) as client:
            tools_result = await client.list_tools()
            result = await client.call_tool("health_check", {})

            assert {tool.name for tool in tools_result.tools} >= {
                "health_check",
                "get_inventory_stock",
                "search_products",
            }
            assert result.structured_content == {"status": "ok"}

    asyncio.run(scenario())
