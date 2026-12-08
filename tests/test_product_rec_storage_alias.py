"""Storage category aliases must become the canonical 存储 hard constraint."""

from __future__ import annotations

import asyncio

import pytest

from agents.product_rec_agent import MOCK_PRODUCTS, SEMANTIC_CANDIDATES, ProductRecAgent


PRODUCTS = [*MOCK_PRODUCTS, *SEMANTIC_CANDIDATES]


@pytest.mark.parametrize(
    "query",
    [
        "推荐存储商品",
        "推荐固态硬盘",
        "推荐硬盘",
        "推荐移动硬盘",
        "推荐SSD",
    ],
)
def test_storage_aliases_normalize_to_canonical_category(query: str):
    intent = ProductRecAgent._build_search_intent(query, None)
    products = ProductRecAgent._filter_and_score(PRODUCTS, intent)

    assert intent["category"] == "存储"
    assert products
    assert {product.product_id for product in products} == {"P011"}
    assert all(product.category == "存储" for product in products)


def test_storage_price_constraint_is_combined_with_category():
    intent = ProductRecAgent._build_search_intent("1200以内的存储", None)
    products = ProductRecAgent._filter_and_score(PRODUCTS, intent)

    assert intent["category"] == "存储"
    assert intent["max_price"] == 1200
    assert [product.product_id for product in products] == ["P011"]
    assert all(product.category == "存储" and product.price <= 1200 for product in products)


def test_storage_no_match_preserves_empty_result_signal():
    agent = ProductRecAgent()

    class EmptyProductSource:
        product_repository = None

        async def search_products(self):
            return []

    agent.product_query_service = EmptyProductSource()  # type: ignore[assignment]
    result = asyncio.run(agent._execute(query="1000以内移动硬盘", num_items=3))

    assert result.products == []
    assert result.data["no_matching_products"] is True
    assert result.data["hard_constraints"]["category"] == "存储"
    assert result.data["hard_constraints"]["max_price"] == 1000
