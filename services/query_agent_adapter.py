"""Explicit injected Agent bridges. No default business clients or Graph wiring.

Stage 5.5's State remains mock-only. The subclass below retains its strict fields
and progress rules but gives Agent results a separate, validated contract. It is
accepted only by the explicitly injected runtime Executor mode.
"""
from __future__ import annotations

from copy import deepcopy
from traceback import extract_tb
from typing import Any, Protocol

import structlog
from pydantic import TypeAdapter, ValidationError, model_validator

from models.schemas import (
    AgentResult, Product, ProductRecResult, InventoryResult, MarketingCopyResult,
    MarketingCopy, PublicAgentData, StockState,
)
from orchestrator.query_graph_state import QueryGraphState
from models.planner_schema import ExecutionPlan
from models.query_workflow_context import HomepageExecutionPlan

logger = structlog.get_logger()
STEPS = {
    'PRODUCT_RETRIEVAL': ('products', 'product_rec', 'PRODUCT_AGENT_FAILED'),
    'INVENTORY_CHECK': ('inventory', 'inventory', 'INVENTORY_AGENT_FAILED'),
    'MARKETING_GENERATION': ('marketing', 'marketing_copy', 'MARKETING_AGENT_FAILED'),
}
PRODUCTS = TypeAdapter(list[Product])
IDS = TypeAdapter(list[str])
STOCK_STATES = TypeAdapter(dict[str, StockState])
COPIES = TypeAdapter(list[MarketingCopy])


class AgentPort(Protocol):
    async def run(self, **kwargs: Any) -> AgentResult: ...


class QueryAdapterError(RuntimeError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


class QueryAgentGraphState(QueryGraphState):
    """Agent-only results; does not weaken/patch the parent mock schema."""
    plan: ExecutionPlan | HomepageExecutionPlan
    @model_validator(mode='after')
    def explicit_progress(self):
        if self.intent.model_dump() != self.plan.intent.model_dump():
            raise ValueError('ADAPTER_INTENT_PLAN_MISMATCH')
        planned = [step.step_name.value for step in self.plan.steps]
        count = len(self.completed_steps)
        if self.completed_steps != planned[:count]:
            raise ValueError('ADAPTER_INVALID_PROGRESS')
        expected = {STEPS[step][0] for step in self.completed_steps}
        failed_key = None
        if self.error is not None:
            if count >= len(planned) or self.current_step != planned[count]:
                raise ValueError('ADAPTER_INVALID_FAILED_STEP')
            failed_key, _, code = STEPS[self.current_step]
            if self.error != code:
                raise ValueError('ADAPTER_INVALID_ERROR_CODE')
            expected.add(failed_key)
        elif self.current_step is not None:
            if not self.completed_steps or self.current_step != self.completed_steps[-1]:
                raise ValueError('ADAPTER_INVALID_CURRENT_STEP')
        if set(self.results) != expected:
            raise ValueError('ADAPTER_INVALID_RESULT_KEYS')
        for key, payload in self.results.items():
            if not isinstance(payload, dict):
                raise ValueError('ADAPTER_AGENT_PAYLOAD_REQUIRED')
            meta = payload.get('_agent')
            if (not isinstance(meta, dict) or set(meta) != {'name','success','degraded'}
                    or type(meta['success']) is not bool or type(meta['degraded']) is not bool):
                raise ValueError('ADAPTER_INVALID_RESULT_METADATA')
            role = next(role for output, role, _ in STEPS.values() if output == key)
            if meta['name'] != role or meta['success'] != (key != failed_key):
                raise ValueError('ADAPTER_INVALID_AGENT_STATUS')
            if key == failed_key and payload.get('error_code') != self.error:
                raise ValueError('ADAPTER_FAILED_RESULT_CODE_REQUIRED')
        # Recheck stored successful payloads too, not just a new Agent return.
        # This is pure structural/relationship validation and invokes no Agent.
        for step in self.completed_steps:
            key, role, _ = STEPS[step]
            QueryAgentAdapter._payload(self, step, AgentResult(
                agent_name=role, data=self.results[key]))
        return self


class QueryAgentAdapter:
    def __init__(self, product_agent: AgentPort | None = None,
                 inventory_agent: AgentPort | None = None,
                 marketing_agent: AgentPort | None = None, *, num_items: int = 10):
        if type(num_items) is not int or not 1 <= num_items <= 20:
            raise ValueError('ADAPTER_INVALID_NUM_ITEMS')
        self.product_agent, self.inventory_agent, self.marketing_agent = (
            product_agent, inventory_agent, marketing_agent)
        self.num_items = num_items

    @staticmethod
    def _state(state: QueryGraphState) -> QueryAgentGraphState:
        if not isinstance(state, QueryGraphState):
            raise QueryAdapterError('ADAPTER_INVALID_STATE')
        try:
            return QueryAgentGraphState.model_validate(state.model_dump(warnings=False))
        except ValidationError as exc:
            raise QueryAdapterError('ADAPTER_INVALID_STATE') from exc

    @staticmethod
    def _failure(state, step, reason, exc=None):
        key, role, code = STEPS[step]
        if exc is not None:
            frames = [{'file':f.filename.replace('\\','/').rsplit('/',1)[-1],
                       'function':f.name,'line':f.lineno}
                      for f in extract_tb(exc.__traceback__)[-8:]]
            logger.error('query_adapter.agent_failed', agent=role, error_code=code,
                         error_type=type(exc).__name__, frames=frames)
        payload = state.model_dump()
        payload.update(current_step=step, error=code, results={**state.results, key:{
            '_agent':{'name':role,'success':False,'degraded':True},
            'error_code':code, 'reason':reason}})
        return QueryAgentGraphState.model_validate(payload)

    @staticmethod
    def _candidate_products(state):
        return PRODUCTS.validate_python(state.results['products']['products'])

    @classmethod
    def _allowed_products(cls, state):
        # Never restore unverified candidates when the allowed list is empty.
        products = cls._candidate_products(state)
        ids = state.results['inventory']['available_products']
        return [p.model_copy(deep=True) for p in products if p.product_id in ids]

    def _arguments(self, state, step):
        if step == 'PRODUCT_RETRIEVAL':
            return {'query':state.intent.effective_query,'user_profile':state.user_profile,
                    'num_items':state.top_k if state.top_k is not None else self.num_items,
                    'strategy':state.strategy}
        if step == 'INVENTORY_CHECK':
            return {'products':self._candidate_products(state)}
        if 'inventory' not in state.results:
            raise ValueError('ADAPTER_INVENTORY_CONFIRMATION_MISSING')
        return {'products':self._allowed_products(state),'user_profile':state.user_profile}

    @staticmethod
    def _payload(state, step, result):
        # Reuse I-06's bounded public diagnostic projection, not raw LLM history.
        data = PublicAgentData.model_validate(result.data).model_dump()
        if step == 'PRODUCT_RETRIEVAL':
            rows = result.products if isinstance(result, ProductRecResult) else result.data.get('products')
            products = PRODUCTS.validate_python([
                p.model_dump(warnings=False) if isinstance(p, Product) else p
                for p in rows] if isinstance(rows, list) else rows)
            ids = [p.product_id for p in products]
            if any(not pid.strip() for pid in ids) or len(ids) != len(set(ids)):
                raise ValueError('ADAPTER_INVALID_PRODUCT_IDS')
            value = state.intent
            if value.negative_features:
                raise ValueError('ADAPTER_NEGATIVE_FEATURE_EVIDENCE_UNSUPPORTED')
            for p in products:
                if ((value.categories and p.category not in value.categories)
                        or (value.price_min is not None and p.price < value.price_min)
                        or (value.price_max is not None and p.price > value.price_max)
                        or (value.brands and p.brand.casefold() not in {b.casefold() for b in value.brands})
                        or p.brand.casefold() in {b.casefold() for b in value.excluded_brands}):
                    raise ValueError('ADAPTER_PRODUCT_VIOLATES_INTENT')
            data['products'] = [p.model_dump() for p in products]
        elif step == 'INVENTORY_CHECK':
            ids = result.available_products if isinstance(result, InventoryResult) else result.data.get('available_products')
            ids = IDS.validate_python(ids, strict=True)
            candidate_ids = {p.product_id for p in QueryAgentAdapter._candidate_products(state)}
            if len(ids) != len(set(ids)) or not set(ids) <= candidate_ids:
                raise ValueError('ADAPTER_FOREIGN_INVENTORY_ID')
            states = result.stock_states if isinstance(result, InventoryResult) else result.data.get('stock_states', {})
            states = STOCK_STATES.validate_python(states)
            if states:
                if not set(states) <= candidate_ids or any(
                    pid not in states or states[pid].status not in {'confirmed_in_stock','degraded_in_stock'}
                    for pid in ids):
                    raise ValueError('ADAPTER_UNKNOWN_OR_UNAVAILABLE_STOCK')
            data.update(available_products=ids, stock_states={pid:s.model_dump() for pid,s in states.items()})
        else:
            rows = result.copies if isinstance(result, MarketingCopyResult) else result.data.get('copies')
            copies = COPIES.validate_python(rows)
            ids = [c.product_id for c in copies]
            allowed = {p.product_id for p in QueryAgentAdapter._allowed_products(state)}
            if len(ids) != len(set(ids)) or set(ids) != allowed:
                raise ValueError('ADAPTER_MARKETING_IDS_MISMATCH')
            data['copies'] = [c.model_dump(by_alias=True) for c in copies]
        return data

    async def _execute(self, state, step, agent):
        state = self._state(state)
        if state.error is not None:
            return state  # No retry or downstream work after a recorded failure.
        planned = [s.step_name.value for s in state.plan.steps]
        index = len(state.completed_steps)
        if index >= len(planned) or planned[index] != step:
            raise QueryAdapterError('ADAPTER_STEP_OUT_OF_ORDER')
        if agent is None or not callable(getattr(agent,'run',None)):
            return self._failure(state,step,'missing_agent')
        key, role, _ = STEPS[step]
        try:
            arguments = self._arguments(state,step)
        except (ValidationError, ValueError) as exc:
            return self._failure(state,step,'invalid_prior_payload',exc)
        try:
            result = await agent.run(**deepcopy(arguments))
        except Exception as exc:
            # Explicit failed state with diagnostic metadata, never an empty
            # successful result. BaseException/cancellation still propagates.
            return self._failure(state,step,'agent_exception',exc)
        if (not isinstance(result, AgentResult) or result.agent_name != role
                or type(result.success) is not bool or type(result.degraded) is not bool):
            return self._failure(state,step,'invalid_agent_result')
        if not result.success:
            return self._failure(state,step,'agent_unsuccessful')
        try:
            data = self._payload(state,step,result)
        except (ValidationError, ValueError, TypeError) as exc:
            return self._failure(state,step,'invalid_agent_payload',exc)
        data['_agent'] = {'name':role,'success':True,'degraded':result.degraded}
        payload = state.model_dump()
        payload.update(current_step=step, completed_steps=[*state.completed_steps,step],
                       results={**state.results,key:data})
        return QueryAgentGraphState.model_validate(payload)

    async def execute_product_node(self, state: QueryGraphState) -> QueryAgentGraphState:
        return await self._execute(state,'PRODUCT_RETRIEVAL',self.product_agent)

    async def execute_inventory_node(self, state: QueryGraphState) -> QueryAgentGraphState:
        return await self._execute(state,'INVENTORY_CHECK',self.inventory_agent)

    async def execute_marketing_node(self, state: QueryGraphState) -> QueryAgentGraphState:
        return await self._execute(state,'MARKETING_GENERATION',self.marketing_agent)

    async def product_retrieval_adapter(self, state: QueryAgentGraphState) -> dict[str, Any]:
        return (await self.execute_product_node(state)).model_dump()

    async def inventory_check_adapter(self, state: QueryAgentGraphState) -> dict[str, Any]:
        return (await self.execute_inventory_node(state)).model_dump()

    async def marketing_generation_adapter(self, state: QueryAgentGraphState) -> dict[str, Any]:
        return (await self.execute_marketing_node(state)).model_dump()
