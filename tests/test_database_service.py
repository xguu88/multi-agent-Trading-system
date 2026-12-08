"""Database service and database-to-Redis inventory integration tests."""

from __future__ import annotations

import asyncio
import os
import sys
from typing import Any

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agents.inventory_agent import InventoryAgent
from models.schemas import Product
from services.database import DatabaseService
from services.inventory_sync import InventorySyncService
from services.redis_inventory import RedisInventoryService


class FakeRedis:
    def __init__(self):
        self.values: dict[str, str] = {}

    async def set(self, key: str, value: Any) -> bool:
        self.values[key] = str(value)
        return True

    async def get(self, key: str) -> str | None:
        return self.values.get(key)

    def pipeline(self, transaction: bool = True):
        return FakePipeline(self)


class FakePipeline:
    def __init__(self, redis_client: FakeRedis):
        self.redis_client = redis_client
        self.commands: list[tuple[str, str, Any]] = []

    def set(self, key: str, value: Any):
        self.commands.append(("set", key, value))
        return self

    def get(self, key: str):
        self.commands.append(("get", key, None))
        return self

    async def execute(self):
        results = []
        for operation, key, value in self.commands:
            if operation == "set":
                self.redis_client.values[key] = str(value)
                results.append(True)
            else:
                results.append(self.redis_client.values.get(key))
        return results


DATABASE_URL = "sqlite+aiosqlite:///:memory:"


def database_product(stock: int = 100) -> Product:
    return Product(
        product_id="P001",
        name="Database Product",
        category="test",
        price=100.0,
        brand="Database Brand",
        seller_id="DB01",
        stock=stock,
        tags=["数据库"],
    )


def test_database_initialization_and_product_query():
    async def scenario():
        service = DatabaseService(DATABASE_URL)
        try:
            await service.create_tables()
            product_count, inventory_count = await service.seed_products(
                [database_product()], allow_demo_seed=True
            )
            product = await service.get_product("P001")

            assert product_count == 1
            assert inventory_count == 1
            assert product is not None
            assert product.name == "Database Product"
            assert len(await service.get_all_products()) == 1
        finally:
            await service.close()

    asyncio.run(scenario())


def test_database_inventory_query():
    async def scenario():
        service = DatabaseService(DATABASE_URL)
        try:
            await service.create_tables()
            await service.seed_products([database_product(stock=100)], allow_demo_seed=True)
            inventory = await service.get_inventory("P001")

            assert inventory is not None
            assert inventory.stock == 100
            assert len(await service.get_all_inventory()) == 1
        finally:
            await service.close()

    asyncio.run(scenario())


def test_database_inventory_syncs_to_redis_and_inventory_agent():
    async def scenario():
        database = DatabaseService(DATABASE_URL)
        redis_client = FakeRedis()
        try:
            await database.create_tables()
            await database.seed_products([database_product(stock=100)], allow_demo_seed=True)

            sync_service = InventorySyncService(
                redis_client=redis_client,
                database_service=database,
            )
            synced_count = await sync_service.sync_all_products()

            agent = InventoryAgent()
            agent.redis_service = RedisInventoryService(redis_client=redis_client)
            # Keep this database-to-Redis integration test hermetic. MCP is
            # validated separately and must not override the fake Redis value.
            agent.inventory_query_service.mcp_enabled = False
            result = await agent.run(
                products=[database_product(stock=500)]
            )

            assert synced_count == 1
            assert redis_client.values["inventory:P001"] == "100"
            assert result.success is True
            assert result.low_stock_alerts[0]["current_stock"] == 100
        finally:
            await database.close()

    asyncio.run(scenario())
