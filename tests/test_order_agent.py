"""OrderAgent MCP-only behavior tests."""

from __future__ import annotations

import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agents.order_agent import OrderAgent
from orchestrator.graph import build_recommendation_graph, route_purchase


class FakeMCPClient:
    def __init__(self, response):
        self.response = response
        self.calls = []

    async def call_tool(self, tool_name, arguments):
        self.calls.append((tool_name, arguments))
        return self.response


def test_order_agent_calls_place_order_through_mcp():
    mcp = FakeMCPClient(
        {
            "order_id": "ORD001",
            "status": "SUCCESS",
            "product_id": "P001",
            "quantity": 1,
        }
    )
    agent = OrderAgent(mcp_client=mcp)  # type: ignore[arg-type]

    result = asyncio.run(
        agent.run(user_id="user001", product_id="P001", quantity=1, idempotency_key="agent-key")
    )

    assert result.success is True
    assert result.order is not None and result.order["order_id"] == "ORD001"
    assert mcp.calls == [
        (
            "place_order",
            {"user_id": "user001", "product_id": "P001", "quantity": 1, "idempotency_key": "agent-key"},
        )
    ]


def test_langgraph_order_branch_is_conditional_and_registered():
    graph = build_recommendation_graph().get_graph()

    assert "purchase_decision" in graph.nodes
    assert "order" in graph.nodes
    assert route_purchase({"order_request": {"confirm": False}}) == "marketing_copy"
    assert route_purchase(
        {
            "order_request": {
                "confirm": True,
                "product_id": "P001",
                "quantity": 1,
            }
        }
    ) == "order"
