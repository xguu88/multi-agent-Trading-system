"""Database-first product repository tests."""

from __future__ import annotations

import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agents.product_rec_agent import MOCK_PRODUCTS
from models.schemas import Product
from services.database import DatabaseService
from services.product_repository import ProductRepository


DATABASE_URL = "sqlite+aiosqlite:///:memory:"


def test_repository_returns_database_products():
    async def scenario():
        database = DatabaseService(DATABASE_URL)
        try:
            await database.create_tables()
            await database.seed_products([
                Product(
                    product_id="DB001",
                    name="Database Only Product",
                    category="database",
                    price=88.0,
                    stock=12,
                    tags=["database"],
                )
            ], allow_demo_seed=True)
            repository = ProductRepository(database, MOCK_PRODUCTS)
            products = await repository.get_products()

            assert [product.product_id for product in products] == ["DB001"]
            assert products[0].stock == 12
            assert products[0].tags == ["database"]
        finally:
            await database.close()

    asyncio.run(scenario())


def test_repository_falls_back_to_mock_products_when_database_fails():
    class FailingDatabaseService:
        async def get_all_products(self):
            raise ConnectionError("Database is unavailable")

    repository = ProductRepository(FailingDatabaseService(), MOCK_PRODUCTS)  # type: ignore[arg-type]

    products = asyncio.run(repository.get_products())

    assert products == MOCK_PRODUCTS
