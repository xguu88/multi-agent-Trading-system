"""Current-query hard constraints must outrank profile preferences."""

from __future__ import annotations

import asyncio

import pytest

from agents.product_rec_agent import MOCK_PRODUCTS, SEMANTIC_CANDIDATES, ProductRecAgent
from models.schemas import UserProfile


PRODUCTS = [*MOCK_PRODUCTS, *SEMANTIC_CANDIDATES]


def profile(
    categories: list[str],
    price_range: tuple[float, float] = (0, 10000),
    tags: dict[str, str] | None = None,
) -> UserProfile:
    return UserProfile(
        user_id="constraint-test",
        preferred_categories=categories,
        price_range=price_range,
        real_time_tags=tags or {},
    )


def selected(query: str, user_profile: UserProfile):
    intent = ProductRecAgent._build_search_intent(query, user_profile)
    return intent, ProductRecAgent._filter_and_score(PRODUCTS, intent)


def test_explicit_phone_budget_survives_conflicting_profile():
    intent, products = selected(
        "5000以内手机，拍照好",
        profile(["耳机"], (6000, 9000)),
    )

    assert intent["category"] == "手机"
    assert intent["max_price"] == 5000
    assert products
    assert all(item.category == "手机" and item.price <= 5000 for item in products)


def test_explicit_phone_category_survives_earphone_profile():
    intent, products = selected("推荐手机", profile(["耳机"]))

    assert intent["category"] == "手机"
    assert products
    assert all(item.category == "手机" for item in products)


def test_explicit_max_price_survives_higher_profile_range():
    intent, products = selected("5000以内手机", profile(["手机"], (7000, 10000)))

    assert intent["max_price"] == 5000
    assert products
    assert all(item.price <= 5000 for item in products)


def test_profile_tags_are_soft_and_camera_products_rank_first():
    intent, products = selected(
        "拍照好的手机",
        profile(["耳机"], tags={"偏好": "游戏 办公 轻薄"}),
    )

    assert intent["category"] == "手机"
    assert len(products) == 5
    assert [item.product_id for item in products[:3]] == ["P018", "P017", "P016"]


def test_no_hard_constraint_match_returns_empty_without_violation(monkeypatch):
    agent = ProductRecAgent()

    async def no_candidates(*args, **kwargs):
        return []

    monkeypatch.setattr(agent, "_recall", no_candidates)
    result = asyncio.run(agent._execute(query="100以内手机", num_items=3))

    assert result.products == []
    assert result.data["no_matching_products"] is True
    assert result.data["hard_constraints"]["category"] == "手机"
    assert result.data["hard_constraints"]["max_price"] == 100


@pytest.mark.parametrize(
    "user_profile",
    [
        profile(["耳机"], (6000, 9000), {"风格": "游戏"}),
        profile(["平板"], (50, 500), {"风格": "办公轻薄"}),
        profile(["手机"], (7000, 10000), {"风格": "拍照"}),
    ],
)
def test_explicit_constraints_are_stable_across_profiles(user_profile):
    intent = ProductRecAgent._build_search_intent("5000以内手机，拍照好", user_profile)

    assert intent["category"] == "手机"
    assert intent["min_price"] is None
    assert intent["max_price"] == 5000
    assert intent["features"] == {"拍照"}


def test_smoke_queries_no_longer_gain_profile_hard_constraints():
    conflicting = profile(["手机", "耳机"], (100, 500))

    earphone_intent, earphones = selected("推荐无线耳机", conflicting)
    budget_intent, budget_products = selected("预算3000以内的商品", conflicting)

    assert earphone_intent["category"] == "耳机"
    assert earphone_intent["max_price"] is None
    assert {item.product_id for item in earphones} == {"P003", "P004"}
    assert budget_intent["category"] is None
    assert budget_intent["max_price"] == 3000
    assert budget_products
    assert all(item.price <= 3000 for item in budget_products)
