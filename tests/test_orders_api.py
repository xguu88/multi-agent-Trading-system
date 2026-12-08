"""FastAPI order endpoint and OrderAgent dependency tests."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import main
from routers.orders import get_order_agent


class FakeOrderAgent:
    def __init__(self, order=None, error=None):
        self.order = order
        self.error = error
        self.calls = []

    async def run(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            success=bool(self.order and self.order.get("status") == "SUCCESS"),
            order=self.order,
            error=self.error,
        )


def post_with_agent(agent: FakeOrderAgent, payload: dict):
    main.app.dependency_overrides[get_order_agent] = lambda: agent
    try:
        return TestClient(main.app).post("/api/v1/orders", json=payload, headers={"Idempotency-Key": "api-test-key"})
    finally:
        main.app.dependency_overrides.clear()


def test_create_order_api_delegates_to_order_agent():
    agent = FakeOrderAgent(
        {
            "order_id": "ORD001",
            "status": "SUCCESS",
            "product_id": "P001",
            "quantity": 1,
        }
    )

    response = post_with_agent(
        agent,
        {"user_id": "user001", "product_id": "P001", "quantity": 1},
    )

    assert response.status_code == 200
    assert response.json() == {
        "order_id": "ORD001",
        "status": "SUCCESS",
        "product_id": "P001",
        "quantity": 1,
    }
    assert agent.calls == [
        {"user_id": "user001", "product_id": "P001", "quantity": 1, "idempotency_key": "api-test-key"}
    ]


def test_create_order_api_returns_conflict_for_insufficient_stock():
    response = post_with_agent(
        FakeOrderAgent(error="库存不足"),
        {"user_id": "user001", "product_id": "P001", "quantity": 9999},
    )

    assert response.status_code == 409
    assert response.json() == {"detail": "库存不足"}


def test_create_order_api_returns_not_found_for_missing_product():
    response = post_with_agent(
        FakeOrderAgent(error="商品不存在"),
        {"user_id": "user001", "product_id": "UNKNOWN", "quantity": 1},
    )

    assert response.status_code == 404
    assert response.json() == {"detail": "商品不存在"}


def test_create_order_api_rejects_invalid_parameters_before_agent_call():
    agent = FakeOrderAgent()

    response = post_with_agent(
        agent,
        {"user_id": "user001", "product_id": "P001", "quantity": 0},
    )

    assert response.status_code == 422
    assert agent.calls == []
