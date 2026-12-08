"""Transactional order business-flow tests."""

from __future__ import annotations

import asyncio
import os
import sys

from sqlalchemy import select

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.order_models import OrderModel
from models.schemas import Product
from services.database import DatabaseService
from services.order_service import OrderService


class FakeInventorySyncService:
    def __init__(self, succeeds: bool = True):
        self.succeeds = succeeds
        self.values: dict[str, int] = {}
        self.calls: list[tuple[str, int]] = []

    async def sync_product_stock(self, product_id: str, stock: int) -> bool:
        self.calls.append((product_id, stock))
        if not self.succeeds:
            return False
        self.values[product_id] = stock
        return True


def product(stock: int) -> Product:
    return Product(
        product_id="P001",
        name="Order Product",
        category="test",
        price=100.0,
        stock=stock,
    )


async def order_rows(database: DatabaseService) -> list[OrderModel]:
    async with database.session_factory() as session:
        result = await session.execute(select(OrderModel))
        return list(result.scalars().all())


def test_create_order_succeeds_and_queues_outbox_without_redis():
    async def scenario():
        database = DatabaseService("sqlite+aiosqlite:///:memory:")
        sync = FakeInventorySyncService()
        try:
            await database.create_tables(include_inventory_outbox=True)
            await database.seed_products([product(stock=100)], allow_demo_seed=True)
            service = OrderService(database, sync)  # type: ignore[arg-type]

            result = await service.create_order("user001", "P001", 1, "service-success")
            inventory = await database.get_inventory("P001")
            orders = await order_rows(database)

            assert result["status"] == "SUCCESS"
            assert result["product_id"] == "P001"
            assert result["quantity"] == 1
            assert result["order_id"].startswith("ORD")
            assert inventory is not None and inventory.stock == 99
            assert sync.calls == [] and sync.values == {}
            assert len(orders) == 1 and orders[0].status == "SUCCESS"
        finally:
            await database.close()

    asyncio.run(scenario())


def test_create_order_fails_when_stock_is_insufficient():
    async def scenario():
        database = DatabaseService("sqlite+aiosqlite:///:memory:")
        sync = FakeInventorySyncService()
        try:
            await database.create_tables(include_inventory_outbox=True)
            await database.seed_products([product(stock=1)], allow_demo_seed=True)
            service = OrderService(database, sync)  # type: ignore[arg-type]

            result = await service.create_order("user001", "P001", 2, "service-insufficient")
            inventory = await database.get_inventory("P001")

            assert result["status"] == "FAILED"
            assert result["error"] == "库存不足"
            assert inventory is not None and inventory.stock == 1
            assert await order_rows(database) == []
            assert sync.calls == []
        finally:
            await database.close()

    asyncio.run(scenario())


def test_redis_failure_does_not_affect_sqlite_success():
    async def scenario():
        database = DatabaseService("sqlite+aiosqlite:///:memory:")
        sync = FakeInventorySyncService(succeeds=False)
        try:
            await database.create_tables(include_inventory_outbox=True)
            await database.seed_products([product(stock=100)], allow_demo_seed=True)
            service = OrderService(database, sync)  # type: ignore[arg-type]

            result = await service.create_order("user001", "P001", 1, "service-redis-failure")
            inventory = await database.get_inventory("P001")

            assert result["status"] == "SUCCESS"
            assert inventory is not None and inventory.stock == 99
            assert len(await order_rows(database)) == 1
            assert sync.calls == []
        finally:
            await database.close()

    asyncio.run(scenario())
