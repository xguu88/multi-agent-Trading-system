"""Batch inventory MCP, Redis pipeline, fallback, and Agent tests."""

from __future__ import annotations

import asyncio
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agents.inventory_agent import InventoryAgent
from mcp import Client
from mcp_server.inventory_tools import get_inventory_batch_stock
from mcp_server.server import mcp
from models.schemas import Product
from services.inventory_query_service import InventoryQueryService
from services.redis_inventory import RedisInventoryService


class FakeRedis:
    def __init__(self, values=None, error: Exception | None = None):
        self.values = values or {}
        self.error = error
        self.pipeline_calls = 0
        self.execute_calls = 0

    def pipeline(self, transaction: bool = True):
        assert transaction is False
        self.pipeline_calls += 1
        return FakePipeline(self)


class FakePipeline:
    def __init__(self, redis_client: FakeRedis):
        self.redis_client = redis_client
        self.keys = []

    def get(self, key):
        self.keys.append(key)
        return self

    async def execute(self):
        self.redis_client.execute_calls += 1
        if self.redis_client.error:
            raise self.redis_client.error
        return [self.redis_client.values.get(key) for key in self.keys]


class FakeMCPClient:
    def __init__(self, response):
        self.response = response
        self.calls = []

    async def call_tool(self, tool_name, arguments):
        self.calls.append((tool_name, arguments))
        return self.response


class FakeBatchRedisService:
    def __init__(self, response):
        self.response = response
        self.calls = []

    async def get_batch_stock(self, product_ids):
        self.calls.append(product_ids)
        return self.response


class FakeDatabaseService:
    async def get_inventory(self, product_id):
        return SimpleNamespace(stock=100) if product_id == "P003" else None


def make_product(product_id: str, stock: int) -> Product:
    return Product(
        product_id=product_id,
        name=f"Product {product_id}",
        category="test",
        price=100.0,
        stock=stock,
    )


def test_redis_batch_stock_uses_one_pipeline_execute():
    redis = FakeRedis(
        {
            "inventory:P001": "500",
            "inventory:P002": "300",
            "inventory:P003": "1000",
        }
    )
    service = RedisInventoryService(redis_client=redis)

    result = asyncio.run(service.get_batch_stock(["P001", "P002", "P003"]))

    assert result == {"P001": 500, "P002": 300, "P003": 1000}
    assert redis.pipeline_calls == 1
    assert redis.execute_calls == 1


def test_redis_batch_stock_returns_none_for_missing_key():
    redis = FakeRedis({"inventory:P001": "500"})
    service = RedisInventoryService(redis_client=redis)

    result = asyncio.run(service.get_batch_stock(["P001", "P002"]))

    assert result == {"P001": 500, "P002": None}


def test_redis_batch_stock_returns_none_when_redis_fails():
    redis = FakeRedis(error=ConnectionError("Redis unavailable"))
    service = RedisInventoryService(redis_client=redis)

    result = asyncio.run(service.get_batch_stock(["P001", "P002"]))

    assert result is None


def test_inventory_query_falls_back_to_local_batch_redis_when_mcp_fails():
    mcp_client = FakeMCPClient(None)
    redis_service = FakeBatchRedisService({"P001": 80, "P002": None})
    service = InventoryQueryService(
        mcp_client=mcp_client,  # type: ignore[arg-type]
        redis_service=redis_service,  # type: ignore[arg-type]
        mcp_enabled=True,
    )

    result = asyncio.run(service.get_batch_stock(["P001", "P002"]))

    assert result == {"P001": 80, "P002": None}
    assert mcp_client.calls == [
        ("get_inventory_batch_stock", {"product_ids": ["P001", "P002"]})
    ]
    assert redis_service.calls == [["P001", "P002"]]


def test_mcp_batch_tool_preserves_database_fallback_for_missing_key():
    result = asyncio.run(
        get_inventory_batch_stock(
            ["P001", "P003"],
            redis_service=FakeBatchRedisService({"P001": 500, "P003": None}),  # type: ignore[arg-type]
            database_service=FakeDatabaseService(),  # type: ignore[arg-type]
        )
    )

    assert result == {"stocks": {"P001": 500, "P003": 100},
                      "sources": {"P001": "redis", "P003": "database"}}


def test_inventory_agent_uses_one_batch_query_and_keeps_product_fallback():
    query_service = FakeBatchRedisService({"P001": 80, "P002": None})
    agent = InventoryAgent()
    agent.inventory_query_service = query_service  # type: ignore[assignment]
    products = [make_product("P001", 500), make_product("P002", 42)]

    result = asyncio.run(agent.run(products=products))

    assert result.success is True
    assert query_service.calls == [["P001", "P002"]]
    alerts = {item["product_id"]: item["current_stock"] for item in result.low_stock_alerts}
    assert alerts == {"P001": 80, "P002": 42}


def test_mcp_server_registers_batch_inventory_tool():
    async def tool_names():
        async with Client(mcp) as client:
            result = await client.list_tools()
            return {tool.name for tool in result.tools}

    assert "get_inventory_batch_stock" in asyncio.run(tool_names())
