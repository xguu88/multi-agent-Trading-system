"""Direct tests for inventory MCP tool behavior."""

from __future__ import annotations

import asyncio
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mcp_server.inventory_tools import get_inventory_stock


class FakeRedisInventoryService:
    def __init__(self, stock: int | None):
        self.stock = stock
        self.calls: list[str] = []

    async def get_stock(self, product_id: str) -> int | None:
        self.calls.append(product_id)
        return self.stock


class FakeDatabaseService:
    def __init__(self, stock: int | None):
        self.stock = stock
        self.calls: list[str] = []

    async def get_inventory(self, product_id: str):
        self.calls.append(product_id)
        if self.stock is None:
            return None
        return SimpleNamespace(product_id=product_id, stock=self.stock)


def test_get_inventory_stock_returns_correct_stock():
    result = asyncio.run(
        get_inventory_stock(
            "P001",
            redis_service=FakeRedisInventoryService(100),  # type: ignore[arg-type]
            database_service=FakeDatabaseService(500),  # type: ignore[arg-type]
        )
    )

    assert result == {"product_id": "P001", "stock": 100, "source": "redis"}


def test_get_inventory_stock_prefers_redis():
    database = FakeDatabaseService(500)
    result = asyncio.run(
        get_inventory_stock(
            "P001",
            redis_service=FakeRedisInventoryService(80),  # type: ignore[arg-type]
            database_service=database,  # type: ignore[arg-type]
        )
    )

    assert result["stock"] == 80
    assert database.calls == []


def test_get_inventory_stock_uses_database_when_redis_is_missing():
    database = FakeDatabaseService(120)
    result = asyncio.run(
        get_inventory_stock(
            "P001",
            redis_service=FakeRedisInventoryService(None),  # type: ignore[arg-type]
            database_service=database,  # type: ignore[arg-type]
        )
    )

    assert result == {"product_id": "P001", "stock": 120, "source": "database"}
    assert database.calls == ["P001"]
