"""
LangGraph state graph for the multi-agent recommendation pipeline.

Visualises the DAG of agent execution:

  [start] -> fan_out -> {user_profile, product_recall}  (parallel)
          -> merge_phase1 -> {rerank, inventory}         (parallel)
          -> merge_phase2 -> purchase_decision
          -> {order (confirmed), marketing_copy (not confirmed)}
          -> aggregate -> [end]
"""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from agents import (
    InventoryAgent,
    MarketingCopyAgent,
    OrderAgent,
    ProductRecAgent,
    UserProfileAgent,
)
from models.schemas import Product, UserProfile, RecommendationResponse
from services.recommendation_memory import get_recommendation_memory
from services.recommendation_validation import build_response, select_products


class OrderRequest(TypedDict, total=False):
    user_id: str
    product_id: str
    quantity: int
    confirm: bool


class PipelineState(TypedDict, total=False):
    request_id: str
    user_id: str
    scene: str
    num_items: int
    context: dict[str, Any]
    session_id: str | None
    prepared: dict[str, Any]
    experiment_group: str

    user_profile: UserProfile | None
    raw_products: list[Product]
    ranked_products: list[Product]
    available_ids: set[str]
    final_products: list[Product]
    marketing_copies: list[dict[str, str]]
    order_request: OrderRequest
    order_result: dict[str, Any] | None

    agent_results: dict[str, Any]
    total_latency_ms: float
    _start_time: float
    response: RecommendationResponse


user_profile_agent = UserProfileAgent()
product_rec_agent = ProductRecAgent()
marketing_copy_agent = MarketingCopyAgent()
inventory_agent = InventoryAgent()
order_agent = OrderAgent()


async def init_node(state: PipelineState) -> PipelineState:
    state["request_id"] = str(uuid.uuid4())
    state["_start_time"] = time.perf_counter()
    state["agent_results"] = {}
    runtime = get_recommendation_memory()
    state["prepared"] = await runtime.prepare(state["user_id"], state.get("session_id"),
        state.get("scene", "homepage"), state.get("context", {}), state["request_id"])
    state["experiment_group"] = state["prepared"]["strategy"].group
    state.setdefault("order_request", {"confirm": False})
    return state

async def user_profile_node(state: PipelineState) -> PipelineState:
    user_profile_agent.feature_store = get_recommendation_memory().features
    result = await user_profile_agent.run(
        user_id=state["user_id"],
        context=state.get("prepared", {}).get("context", state.get("context", {})),
    )
    state["user_profile"] = getattr(result, "profile", None)
    state["agent_results"]["user_profile"] = result
    return state


async def product_recall_node(state: PipelineState) -> PipelineState:
    result = await product_rec_agent.run(
        user_profile=None,
        num_items=state.get("num_items", 10) * 2,
        query=state.get("prepared", {}).get("query", state.get("scene", "")),
    )
    state["raw_products"] = getattr(result, "products", [])
    state["agent_results"]["product_recall"] = result
    return state


async def parallel_phase1(state: PipelineState) -> PipelineState:
    """Run user_profile and product_recall in parallel."""
    profile_state, recall_state = await asyncio.gather(
        user_profile_node(dict(state)),#分析用户画像
        product_recall_node(dict(state)),#根据爱好与库存推荐商品
    )
    state.update(profile_state)
    state.update(recall_state)
    return state


async def rerank_node(state: PipelineState) -> PipelineState:
    result = await product_rec_agent.run(
        user_profile=state.get("user_profile"),
        num_items=len(state.get("raw_products", [])) or state.get("num_items", 10),
        query=state.get("prepared", {}).get("query", state.get("scene", "")),
        candidates=state.get("raw_products", []),
        strategy=state["prepared"]["strategy"].strategy if "prepared" in state else None,
    )
    state["ranked_products"] = getattr(result, "products", state.get("raw_products", []))
    state["agent_results"]["rerank"] = result
    return state


async def inventory_node(state: PipelineState) -> PipelineState:
    result = await inventory_agent.run(
        products=state.get("raw_products", []),
    )
    state["available_ids"] = set(getattr(result, "available_products", []))
    state["agent_results"]["inventory"] = result
    return state


async def parallel_phase2(state: PipelineState) -> PipelineState:
    """Run rerank and inventory in parallel."""
    rerank_state, inv_state = await asyncio.gather(
        rerank_node(dict(state)),#根据用户画像重新排序
        inventory_node(dict(state)),#从redis里面找出是否有库存
    )
    state.update(rerank_state)
    state.update(inv_state)
    return state


async def filter_node(state: PipelineState) -> PipelineState:
    ranked = state.get("ranked_products", [])
    avail = state.get("available_ids", set())
    num = state.get("num_items", 10)
    state["final_products"] = select_products(state.get("raw_products", []), ranked, avail, num)
    return state


async def purchase_decision_node(state: PipelineState) -> PipelineState:
    """Preserve recommendation flow unless an explicit purchase is confirmed."""
    state.setdefault("order_request", {"confirm": False})
    return state


def route_purchase(state: PipelineState) -> str:
    request = state.get("order_request", {})
    try:
        quantity = int(request.get("quantity", 0))
    except (TypeError, ValueError):
        quantity = 0
    if (
        request.get("confirm") is True
        and request.get("product_id")
        and quantity > 0
    ):
        return "order"
    return "marketing_copy"


async def order_node(state: PipelineState) -> PipelineState:
    request = dict(state.get("order_request", {}))
    request.setdefault("user_id", state["user_id"])

    result = await order_agent.run(order_request=request)
    state["order_result"] = getattr(result, "order", None)
    state["agent_results"]["order"] = result
    return state


async def marketing_copy_node(state: PipelineState) -> PipelineState:
    result = await marketing_copy_agent.run(
        user_profile=state.get("user_profile"),
        products=state.get("final_products", []),
    )
    state["marketing_copies"] = getattr(result, "copies", [])
    state["agent_results"]["marketing_copy"] = result
    return state


async def aggregate_node(state: PipelineState) -> PipelineState:
    state["total_latency_ms"] = (time.perf_counter() - state.get("_start_time", 0)) * 1000
    state["response"] = build_response(
        inventory_allowed_ids=state.get("available_ids", set()),
        request_id=state["request_id"], user_id=state["user_id"],
        products=state.get("final_products", []),
        marketing_copies=state.get("marketing_copies", []),
        experiment_group=state.get("experiment_group", "control"),
        memory=state["prepared"]["memory"], experiment=state["prepared"]["strategy"],
        agent_results=state.get("agent_results", {}),
        total_latency_ms=state["total_latency_ms"],
    )
    state["response"].memory, state["response"].experiment = await get_recommendation_memory().complete(
        state["prepared"], state["user_id"], state.get("session_id"), state.get("final_products", []),
        state["agent_results"]["rerank"], state["agent_results"]["user_profile"])
    state["total_latency_ms"] = (time.perf_counter() - state["_start_time"]) * 1000
    state["response"].total_latency_ms = state["total_latency_ms"]
    return state


def build_recommendation_graph() -> StateGraph:
    """Build and compile the LangGraph state graph."""
    graph = StateGraph(PipelineState)

    graph.add_node("init", init_node)
    graph.add_node("parallel_phase1", parallel_phase1)
    graph.add_node("parallel_phase2", parallel_phase2)
    graph.add_node("filter", filter_node)
    graph.add_node("purchase_decision", purchase_decision_node)
    graph.add_node("order", order_node)
    graph.add_node("marketing_copy", marketing_copy_node)
    graph.add_node("aggregate", aggregate_node)

    graph.set_entry_point("init")
    graph.add_edge("init", "parallel_phase1")
    graph.add_edge("parallel_phase1", "parallel_phase2")
    graph.add_edge("parallel_phase2", "filter")
    graph.add_edge("filter", "purchase_decision")
    graph.add_conditional_edges(
        "purchase_decision",
        route_purchase,
        {
            "order": "order",
            "marketing_copy": "marketing_copy",
        },
    )
    graph.add_edge("order", "marketing_copy")
    graph.add_edge("marketing_copy", "aggregate")
    graph.add_edge("aggregate", END)

    return graph.compile()
