"""Isolated lifecycle: injected reads, pure pending-event construction, projection.

Nothing here imports persistence, creates a client, saves exposure or executes a
business Agent. The injected writer port is explicitly a PURE event builder.
"""
from __future__ import annotations

from typing import Protocol
from uuid import uuid4

from pydantic import TypeAdapter, ValidationError

from models.schemas import Product, StockState, PublicMarketingCopy
from models.workflow_response import WorkflowResponse, MemoryUpdateEvent
from services.query_agent_adapter import QueryAgentGraphState
from services.recommendation_validation import select_products
from .query_graph_state import QueryGraphState
from .workflow_context_nodes import MemoryContextNode, MemoryContextPort


class WorkflowLifecycleError(ValueError):
    def __init__(self, code: str, *, agent_error_code: str | None = None):
        self.code = code
        self.agent_error_code = agent_error_code
        super().__init__(code)


class PendingMemoryWriter(Protocol):
    # No write/save/commit method is part of this contract. Never inject a real
    # store as an event builder; persistence needs later explicit authorization.
    def build_update_event(self, event: MemoryUpdateEvent) -> MemoryUpdateEvent: ...


def _snapshot(state):
    if not isinstance(state, QueryGraphState):
        raise WorkflowLifecycleError('WORKFLOW_LIFECYCLE_INVALID_STATE')
    return type(state).model_validate(state.model_dump())


def _business_complete(state):
    if state.error is not None:
        raise WorkflowLifecycleError('WORKFLOW_LIFECYCLE_AGENT_FAILED', agent_error_code=state.error)
    if state.completed_steps != [step.step_name.value for step in state.plan.steps]:
        raise WorkflowLifecycleError('WORKFLOW_LIFECYCLE_INCOMPLETE')
    if not isinstance(state, QueryAgentGraphState):
        raise WorkflowLifecycleError('WORKFLOW_LIFECYCLE_BUSINESS_STATE_REQUIRED')
    if not {'products','inventory','marketing'} <= set(state.results):
        raise WorkflowLifecycleError('WORKFLOW_LIFECYCLE_RESULTS_MISSING')


def _project(state) -> WorkflowResponse:
    _business_complete(state)
    candidates = TypeAdapter(list[Product]).validate_python(state.results['products']['products'])
    inventory = state.results['inventory']
    # Reuse production's same-candidate-set selector. No recall, ranking,
    # availability inference, stock querying or new hard-constraint algorithm.
    products = select_products(candidates, candidates, inventory['available_products'], state.top_k or 10)
    selected = {product.product_id for product in products}
    copies = TypeAdapter(list[PublicMarketingCopy]).validate_python(state.results['marketing']['copies'])
    states = TypeAdapter(dict[str, StockState]).validate_python(inventory['stock_states'])
    # Legacy ID-only inventory results carry no status evidence. Preserve that
    # compatibility explicitly as UNKNOWN, never invent real-time confirmation.
    status = {product.product_id:states.get(product.product_id,
              StockState(stock=None, status='unknown', source='unknown')) for product in products}
    return WorkflowResponse(products=products,
        marketing=[copy for copy in copies if copy.product_id in selected],
        inventory_status=status, strategy=state.strategy, context=state.context,
        memory_status='UPDATE_PENDING' if state.memory_update_pending else state.memory_load_status,
        exposure_pending=state.context.exposure_pending)


class MemoryLoadNode:
    def __init__(self, reader: MemoryContextPort | None = None):
        self.reader = reader
        self.node = MemoryContextNode(reader)

    async def execute(self, state: QueryGraphState) -> QueryGraphState:
        output = await self.node.execute(state)
        status = 'NO_MEMORY' if self.reader is None else ('LOADED' if output.user_profile is not None else 'COLD_START')
        return type(output).model_validate({**output.model_dump(), 'memory_load_status':status})

    async def __call__(self, state):
        output = await self.execute(state)
        return {'context':output.context.model_dump(), 'memory_load_status':output.memory_load_status}


class MemoryUpdateNode:
    def __init__(self, writer: PendingMemoryWriter | None = None):
        self.writer = writer

    async def execute(self, state: QueryGraphState) -> QueryGraphState:
        state = _snapshot(state)
        projected = _project(state)
        if state.memory_update_pending:
            return state  # Request-local idempotency; not a persistence receipt.
        proposal = MemoryUpdateEvent(event_id=str(uuid4()), query=state.intent.effective_query,
                                     product_ids=[p.product_id for p in projected.products])
        event = proposal
        if self.writer is not None:
            # Only pure preparation. A writer without this method fails before
            # ANY write/save method could be called; program errors propagate.
            event = self.writer.build_update_event(proposal.model_copy(deep=True))
            if not isinstance(event, MemoryUpdateEvent):
                raise WorkflowLifecycleError('WORKFLOW_MEMORY_EVENT_INVALID')
            try:
                event = MemoryUpdateEvent.model_validate(event.model_dump())
            except ValidationError as exc:
                raise WorkflowLifecycleError('WORKFLOW_MEMORY_EVENT_INVALID') from exc
            if event != proposal:
                raise WorkflowLifecycleError('WORKFLOW_MEMORY_EVENT_CHANGED')
        payload = {**state.model_dump(), 'memory_update_pending':True, 'memory_update_event':event}
        if state.response is not None:
            payload['response'] = WorkflowResponse.model_validate({**state.response.model_dump(),
                                                                  'memory_status':'UPDATE_PENDING'})
        return type(state).model_validate(payload)

    async def __call__(self, state):
        output = await self.execute(state)
        return {'memory_update_pending':output.memory_update_pending,
                'memory_update_event':output.memory_update_event.model_dump(),
                'response':output.response.model_dump() if output.response is not None else None}


class ResponseBuildNode:
    def build(self, state: QueryGraphState) -> WorkflowResponse:
        return _project(_snapshot(state))

    async def execute(self, state: QueryGraphState) -> QueryGraphState:
        state = _snapshot(state)
        response = _project(state)
        return type(state).model_validate({**state.model_dump(), 'response':response})

    async def __call__(self, state):
        return {'response':(await self.execute(state)).response.model_dump()}
