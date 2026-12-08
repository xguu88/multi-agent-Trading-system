"""Inventory synchronization tests."""

from __future__ import annotations

import asyncio
import os
import sys
from typing import Any

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.schemas import Product
from services.inventory_sync import InventorySyncService


class FakeRedis:
    def __init__(self, error: Exception | None = None):
        self.values: dict[str, str] = {}
        self.error = error
        self.pipeline_calls = 0
        self.execute_calls = 0

    async def set(self, key: str, value: Any) -> bool:
        if self.error:
            raise self.error
        self.values[key] = str(value)
        return True

    def pipeline(self):
        self.pipeline_calls += 1
        return FakePipeline(self)


class FakePipeline:
    def __init__(self, redis_client: FakeRedis):
        self.redis_client = redis_client
        self.commands: list[tuple[str, Any]] = []

    def set(self, key: str, value: Any):
        self.commands.append((key, value))
        return self

    async def execute(self):
        self.redis_client.execute_calls += 1
        if self.redis_client.error:
            raise self.redis_client.error
        for key, value in self.commands:
            self.redis_client.values[key] = str(value)
        return [True] * len(self.commands)


def make_product(product_id: str, stock: int) -> Product:
    return Product(
        product_id=product_id,
        name=f"Product {product_id}",
        category="test",
        price=100.0,
        stock=stock,
    )


def test_sync_product_stock_writes_inventory_key():
    redis_client = FakeRedis()
    service = InventorySyncService(redis_client=redis_client)

    success = asyncio.run(service.sync_product_stock("P001", 100))

    assert success is True
    assert redis_client.values["inventory:P001"] == "100"


def test_sync_all_products_returns_successful_count():
    redis_client = FakeRedis()
    service = InventorySyncService(redis_client=redis_client)
    products = [make_product("P001", 500), make_product("P002", 300)]

    synced_count = asyncio.run(service.sync_all_products(products))

    assert synced_count == 2
    assert redis_client.values == {
        "inventory:P001": "500",
        "inventory:P002": "300",
    }
    assert redis_client.pipeline_calls == 1
    assert redis_client.execute_calls == 1


def test_sync_does_not_raise_when_redis_is_unavailable():
    redis_client = FakeRedis(error=ConnectionError("Redis is unavailable"))
    service = InventorySyncService(redis_client=redis_client)

    synced_count = asyncio.run(
        service.sync_all_products(
            [make_product("P001", 100), make_product("P002", 250)]
        )
    )

    assert synced_count == 0
    assert redis_client.pipeline_calls == 1
    assert redis_client.execute_calls == 1
