"""Redis inventory lookup and fallback tests."""

from __future__ import annotations

import asyncio
import os
import sys
from typing import Any

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agents.inventory_agent import InventoryAgent
from models.schemas import Product
from services.redis_inventory import RedisInventoryService


class FakeRedis:
    def __init__(self, values: dict[str, Any] | None = None, error: Exception | None = None):
        self.values = values or {}
        self.error = error

    async def get(self, key: str) -> Any:
        if self.error:
            raise self.error
        return self.values.get(key)

    def pipeline(self, transaction: bool = True):
        return FakePipeline(self)


class FakePipeline:
    def __init__(self, redis_client: FakeRedis):
        self.redis_client = redis_client
        self.keys: list[str] = []

    def get(self, key: str):
        self.keys.append(key)
        return self

    async def execute(self):
        if self.redis_client.error:
            raise self.redis_client.error
        return [self.redis_client.values.get(key) for key in self.keys]


def make_product(stock: int) -> Product:
    return Product(
        product_id="P001",
        name="Test Product",
        category="test",
        price=100.0,
        stock=stock,
    )


def test_inventory_agent_uses_redis_stock_when_key_exists():
    agent = InventoryAgent()
    agent.redis_service = RedisInventoryService(
        redis_client=FakeRedis({"inventory:P001": "100"})
    )
    # This unit test isolates the direct Redis path; MCP coverage lives in the
    # InventoryQueryService tests and must not reach the developer's live MCP.
    agent.inventory_query_service.mcp_enabled = False

    result = asyncio.run(agent.run(products=[make_product(stock=500)]))

    assert result.success is True
    assert result.low_stock_alerts[0]["current_stock"] == 100


def test_inventory_agent_falls_back_when_key_is_missing():
    agent = InventoryAgent()
    agent.redis_service = RedisInventoryService(redis_client=FakeRedis())
    agent.inventory_query_service.mcp_enabled = False

    result = asyncio.run(agent.run(products=[make_product(stock=42)]))

    assert result.success is True
    assert result.low_stock_alerts[0]["current_stock"] == 42


def test_inventory_agent_falls_back_when_redis_is_unavailable():
    agent = InventoryAgent()
    agent.redis_service = RedisInventoryService(
        redis_client=FakeRedis(error=ConnectionError("Redis is unavailable"))
    )
    agent.inventory_query_service.mcp_enabled = False

    result = asyncio.run(agent.run(products=[make_product(stock=25)]))

    assert result.success is True
    assert result.available_products == ["P001"]
    assert result.low_stock_alerts[0]["current_stock"] == 25
