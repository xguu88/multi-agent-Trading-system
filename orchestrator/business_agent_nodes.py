"""Injected business nodes; delegate all boundary checks to the existing Adapter.

No concrete Agent construction, RAG implementation, persistence, or side effects
outside the explicitly injected Agent ports. Result views are sanitized Adapter
envelopes, NOT the original internal AgentResult/LLM responses.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

from services.query_agent_adapter import AgentPort, QueryAgentAdapter, QueryAgentGraphState
from .query_graph_state import QueryGraphState


class BusinessAgentGraphState(QueryAgentGraphState):
    """Read-only views over canonical results; no duplicated graph channels."""
    @property
    def product_result(self) -> dict[str, Any] | None:
        return deepcopy(self.results.get('products'))

    @property
    def inventory_result(self) -> dict[str, Any] | None:
        return deepcopy(self.results.get('inventory'))

    @property
    def marketing_result(self) -> dict[str, Any] | None:
        return deepcopy(self.results.get('marketing'))


class ProductRetrievalNode:
    def __init__(self, agent: AgentPort | None = None):
        self.adapter = QueryAgentAdapter(product_agent=agent)

    async def execute(self, state: QueryGraphState) -> BusinessAgentGraphState:
        output = await self.adapter.execute_product_node(state)
        return BusinessAgentGraphState.model_validate(output.model_dump())

    async def __call__(self, state):
        # Let LangGraph use its configured State schema; do not coerce runtime
        # results into the base mock schema via an inferred input annotation.
        return (await self.execute(state)).model_dump()


class InventoryCheckNode:
    def __init__(self, agent: AgentPort | None = None):
        self.adapter = QueryAgentAdapter(inventory_agent=agent)

    async def execute(self, state: QueryGraphState) -> BusinessAgentGraphState:
        output = await self.adapter.execute_inventory_node(state)
        return BusinessAgentGraphState.model_validate(output.model_dump())

    async def __call__(self, state):
        return (await self.execute(state)).model_dump()


class MarketingGenerationNode:
    def __init__(self, agent: AgentPort | None = None):
        self.adapter = QueryAgentAdapter(marketing_agent=agent)

    async def execute(self, state: QueryGraphState) -> BusinessAgentGraphState:
        output = await self.adapter.execute_marketing_node(state)
        return BusinessAgentGraphState.model_validate(output.model_dump())

    async def __call__(self, state):
        return (await self.execute(state)).model_dump()
