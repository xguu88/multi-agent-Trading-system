"""ProductQueryService MCP and repository fallback tests."""

from __future__ import annotations

import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.schemas import Product
from services.product_query_service import ProductQueryService


class FakeMCPClient:
    def __init__(self, response):
        self.response = response
        self.calls = []

    async def call_tool(self, tool_name, arguments):
        self.calls.append((tool_name, arguments))
        return self.response


class FakeProductRepository:
    def __init__(self, products):
        self.products = products
        self.calls = 0

    async def get_products(self):
        self.calls += 1
        return self.products


def make_product(product_id: str) -> Product:
    return Product(
        product_id=product_id,
        name=f"Product {product_id}",
        category="test",
        price=100.0,
        stock=10,
    )


def test_product_query_returns_mcp_products():
    repository = FakeProductRepository([make_product("REPO")])
    service = ProductQueryService(
        product_repository=repository,  # type: ignore[arg-type]
        mcp_client=FakeMCPClient([make_product("MCP").model_dump()]),  # type: ignore[arg-type]
        mcp_enabled=True,
    )

    products = asyncio.run(service.search_products())

    assert [product.product_id for product in products] == ["MCP"]
    assert repository.calls == 0


def test_product_query_falls_back_to_repository_when_mcp_fails():
    repository = FakeProductRepository([make_product("REPO")])
    service = ProductQueryService(
        product_repository=repository,  # type: ignore[arg-type]
        mcp_client=FakeMCPClient(None),  # type: ignore[arg-type]
        mcp_enabled=True,
    )

    products = asyncio.run(service.search_products())

    assert [product.product_id for product in products] == ["REPO"]
    assert repository.calls == 1


def test_valid_empty_mcp_result_does_not_fall_back():
    repository = FakeProductRepository([make_product("REPO")])
    service = ProductQueryService(
        product_repository=repository,  # type: ignore[arg-type]
        mcp_client=FakeMCPClient([]),  # type: ignore[arg-type]
        mcp_enabled=True,
    )

    products = asyncio.run(service.search_products(category="missing"))

    assert products == []
    assert repository.calls == 0


def test_product_query_skips_mcp_when_disabled():
    mcp = FakeMCPClient([make_product("MCP").model_dump()])
    repository = FakeProductRepository([make_product("REPO")])
    service = ProductQueryService(
        product_repository=repository,  # type: ignore[arg-type]
        mcp_client=mcp,  # type: ignore[arg-type]
        mcp_enabled=False,
    )

    products = asyncio.run(service.search_products())

    assert [product.product_id for product in products] == ["REPO"]
    assert mcp.calls == []
