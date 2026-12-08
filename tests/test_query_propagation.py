"""HTTP and LangGraph scene-to-ProductRecAgent query propagation tests."""

from __future__ import annotations

import asyncio
import os
import sys

from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import main
import orchestrator.graph as graph_module
from agents.product_rec_agent import ProductRecAgent
from models.schemas import (
    InventoryResult,
    MarketingCopyResult,
    ProductRecResult,
    UserProfileResult,
)
from orchestrator.supervisor import SupervisorOrchestrator


QUERY = "5000以内手机，拍照好"
CAMERA_TAGS = {"拍照", "影像", "人像", "长焦"}


class EmptyProductQueryService:
    def __init__(self):
        self.product_repository = None

    async def search_products(self):
        return []


class FakeUserProfileAgent:
    async def run(self, **kwargs):
        return UserProfileResult(success=True, profile=None)


class FakeInventoryAgent:
    async def run(self, **kwargs):
        products = kwargs.get("products", [])
        return InventoryResult(
            success=True,
            available_products=[product.product_id for product in products],
        )


class FakeMarketingCopyAgent:
    async def run(self, **kwargs):
        return MarketingCopyResult(success=True, copies=[])


class RecordingProductRecAgent:
    def __init__(self):
        self.calls = []

    async def run(self, **kwargs):
        self.calls.append(kwargs)
        return ProductRecResult(success=True, products=[])


def semantic_product_agent() -> ProductRecAgent:
    agent = ProductRecAgent()
    agent.product_query_service = EmptyProductQueryService()  # type: ignore[assignment]
    return agent


def assert_semantic_products(products):
    assert len(products) == 3
    assert all(product["category"] == "手机" for product in products)
    assert all(product["price"] <= 5000 for product in products)
    assert all(product["score"] > 0 for product in products)
    assert all(CAMERA_TAGS.intersection(product["tags"]) for product in products)


def test_recommend_api_propagates_scene_to_product_rec_agent(monkeypatch):
    supervisor = SupervisorOrchestrator()
    supervisor.user_profile_agent = FakeUserProfileAgent()  # type: ignore[assignment]
    supervisor.product_rec_agent = semantic_product_agent()
    supervisor.inventory_agent = FakeInventoryAgent()  # type: ignore[assignment]
    supervisor.marketing_copy_agent = FakeMarketingCopyAgent()  # type: ignore[assignment]
    monkeypatch.setattr(main, "supervisor", supervisor)

    response = TestClient(main.app).post(
        "/api/v1/recommend",
        json={"user_id": "query-user", "scene": QUERY, "num_items": 3},
    )

    assert response.status_code == 200
    assert_semantic_products(response.json()["products"])


def test_langgraph_product_nodes_propagate_scene_as_query(monkeypatch):
    agent = RecordingProductRecAgent()
    monkeypatch.setattr(graph_module, "product_rec_agent", agent)
    state = {
        "user_id": "query-user",
        "scene": QUERY,
        "num_items": 3,
        "user_profile": None,
        "raw_products": [],
        "agent_results": {},
    }

    async def scenario():
        await graph_module.product_recall_node(dict(state))
        await graph_module.rerank_node(dict(state))

    asyncio.run(scenario())

    assert len(agent.calls) == 2
    assert all(call["query"] == QUERY for call in agent.calls)
    assert agent.calls[0]["num_items"] == 6
    assert agent.calls[1]["num_items"] == 3
