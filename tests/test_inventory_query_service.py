"""InventoryQueryService fallback-chain tests."""

from __future__ import annotations

import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from services.inventory_query_service import InventoryQueryService


class FakeMCPClient:
    def __init__(self, response):
        self.response = response
        self.calls = []

    async def call_tool(self, tool_name, arguments):
        self.calls.append((tool_name, arguments))
        return self.response


class FakeRedisService:
    def __init__(self, stock=None, error: Exception | None = None):
        self.stock = stock
        self.error = error
        self.calls = []

    async def get_stock(self, product_id):
        self.calls.append(product_id)
        if self.error:
            raise self.error
        return self.stock


def test_inventory_query_returns_mcp_stock():
    redis = FakeRedisService(stock=500)
    service = InventoryQueryService(
        mcp_client=FakeMCPClient({"product_id": "P001", "stock": 100}),  # type: ignore[arg-type]
        redis_service=redis,  # type: ignore[arg-type]
        mcp_enabled=True,
    )

    stock = asyncio.run(service.get_stock("P001"))

    assert stock == 100
    assert redis.calls == []


def test_inventory_query_falls_back_to_redis_when_mcp_fails():
    redis = FakeRedisService(stock=80)
    service = InventoryQueryService(
        mcp_client=FakeMCPClient(None),  # type: ignore[arg-type]
        redis_service=redis,  # type: ignore[arg-type]
        mcp_enabled=True,
    )

    stock = asyncio.run(service.get_stock("P001"))

    assert stock == 80
    assert redis.calls == ["P001"]


def test_inventory_query_returns_none_when_redis_fails():
    service = InventoryQueryService(
        mcp_client=FakeMCPClient(None),  # type: ignore[arg-type]
        redis_service=FakeRedisService(error=ConnectionError("Redis down")),  # type: ignore[arg-type]
        mcp_enabled=True,
    )

    stock = asyncio.run(service.get_stock("P001"))

    assert stock is None


def test_inventory_query_skips_mcp_when_disabled():
    mcp = FakeMCPClient({"product_id": "P001", "stock": 100})
    redis = FakeRedisService(stock=80)
    service = InventoryQueryService(
        mcp_client=mcp,  # type: ignore[arg-type]
        redis_service=redis,  # type: ignore[arg-type]
        mcp_enabled=False,
    )

    stock = asyncio.run(service.get_stock("P001"))

    assert stock == 80
    assert mcp.calls == []
