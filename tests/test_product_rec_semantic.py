"""ProductRecAgent deterministic semantic filtering and scoring tests."""

from __future__ import annotations

import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agents.product_rec_agent import ProductRecAgent
from models.schemas import UserProfile


class EmptyProductQueryService:
    def __init__(self):
        self.product_repository = None

    async def search_products(self):
        return []


def make_agent() -> ProductRecAgent:
    agent = ProductRecAgent()
    agent.product_query_service = EmptyProductQueryService()  # type: ignore[assignment]
    return agent


def assert_phone_camera_top3(products):
    assert len(products) == 3
    assert all(product.category == "手机" for product in products)
    assert all(product.price <= 5000 for product in products)
    assert all(product.score > 0 for product in products)
    assert all(
        {"拍照", "影像", "人像", "长焦"}.intersection(product.tags)
        for product in products
    )
    assert [product.score for product in products] == sorted(
        [product.score for product in products], reverse=True
    )


def test_query_returns_scored_phone_camera_top3_under_budget():
    result = asyncio.run(
        make_agent().run(query="5000以内手机，拍照好", num_items=3)
    )

    assert result.success is True
    assert_phone_camera_top3(result.products)


def test_user_profile_constraints_produce_same_strict_result():
    profile = UserProfile(
        user_id="semantic-user",
        preferred_categories=["手机"],
        price_range=(0, 5000),
        real_time_tags={"需求": "拍照好，重视影像和人像"},
    )

    result = asyncio.run(
        make_agent().run(user_profile=profile, num_items=3)
    )

    assert result.success is True
    assert_phone_camera_top3(result.products)
