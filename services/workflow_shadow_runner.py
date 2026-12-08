"""Observation only: explicit read-only ports or captured response replay.

NEVER call normal Supervisor.recommend / QueryWorkflowService.execute here.
They have no enforceable read-only contract. A method name is not a security
proof: custom injected shadow implementations still require source review.
No production adapters are installed by this module; snapshots are the safe
built-in route. Replay timing is NOT original pipeline execution timing.
"""
from __future__ import annotations

import asyncio
from time import perf_counter
from typing import Callable, Protocol
from uuid import uuid4

from langgraph.errors import NodeCancelledError

from models.schemas import RecommendationResponse, StockState
from models.workflow_request import WorkflowRequest
from models.workflow_response import WorkflowResponse
from models.workflow_shadow_result import (WorkflowShadowResult, ShadowBranchResult,
    ShadowRecommendationSummary, ShadowComparison, ShadowLatency)


class ReadOnlySupervisorPort(Protocol):
    async def recommend_shadow(self, request: WorkflowRequest) -> RecommendationResponse: ...


class ReadOnlyWorkflowPort(Protocol):
    async def execute_shadow(self, request: WorkflowRequest) -> WorkflowResponse: ...


class ShadowInputError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def _safe_code(value):
    return value if (isinstance(value,str) and value.startswith(('SHADOW_','WORKFLOW_','QUERY_',
        'PLAN_','PRODUCT_','INVENTORY_','MARKETING_')) and 0 < len(value) <= 128 and value.isascii()
        and all(c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ_0123456789' for c in value)) else None


class SupervisorResponseReplay:
    """Captured PUBLIC old response; no Supervisor call, writes, or clients."""
    def __init__(self, request: WorkflowRequest, response: RecommendationResponse):
        self._request = WorkflowRequest.model_validate(request.model_dump())
        self._response = RecommendationResponse.model_validate(response.model_dump(warnings=False)).model_copy(deep=True)
        if request.user_id is not None and response.user_id != request.user_id:
            raise ShadowInputError('SHADOW_REPLAY_USER_MISMATCH')

    async def recommend_shadow(self, request):
        if request != self._request:
            raise ShadowInputError('SHADOW_REPLAY_REQUEST_MISMATCH')
        return self._response.model_copy(deep=True)


class WorkflowResponseReplay:
    """Captured internal new response. Runner projects away private context."""
    def __init__(self, request: WorkflowRequest, response: WorkflowResponse):
        self._request = WorkflowRequest.model_validate(request.model_dump())
        self._response = WorkflowResponse.model_validate(response.model_dump(warnings=False)).model_copy(deep=True)
        profile = response.context.user_profile
        if request.user_id is not None and profile is not None and profile.user_id != request.user_id:
            raise ShadowInputError('SHADOW_REPLAY_USER_MISMATCH')

    async def execute_shadow(self, request):
        if request != self._request:
            raise ShadowInputError('SHADOW_REPLAY_REQUEST_MISMATCH')
        return self._response.model_copy(deep=True)


def _summary(value, branch):
    if branch == 'old':
        if not isinstance(value, RecommendationResponse):
            raise ShadowInputError('SHADOW_INVALID_OLD_RESPONSE')
        value = RecommendationResponse.model_validate(value.model_dump(warnings=False))
        if any(not result.success for result in value.agent_results.values()):
            raise ShadowInputError('SHADOW_OLD_AGENT_FAILED')
        inventory = value.agent_results.get('inventory')
        states = getattr(inventory,'stock_states',None) or {}
        strategy = value.experiment.strategy if value.experiment is not None else None
        marketing_empty = not value.marketing_copies
        degraded = any(result.degraded for result in value.agent_results.values()) or bool(
            value.memory is not None and value.memory.degraded)
        reported = value.total_latency_ms
    else:
        if not isinstance(value, WorkflowResponse):
            raise ShadowInputError('SHADOW_INVALID_NEW_RESPONSE')
        value = WorkflowResponse.model_validate(value.model_dump(warnings=False))
        states, strategy = value.inventory_status, value.strategy
        marketing_empty, reported = not value.marketing, None
        degraded = any(s.status in {'unknown','degraded_in_stock'} for s in states.values())
    ids = [product.product_id for product in value.products]
    # Do not infer strategy from experiment_group or real-time stock from IDs.
    inventory_status = {pid:states.get(pid, StockState(stock=None,status='unknown',source='unknown')) for pid in ids}
    return ShadowRecommendationSummary(product_ids=ids,product_count=len(ids),
        strategy=strategy, inventory_status=inventory_status, marketing_empty=marketing_empty,
        degraded=degraded, reported_latency_ms=reported)


class ResultComparator:
    @staticmethod
    def compare(old: ShadowBranchResult, new: ShadowBranchResult) -> ShadowComparison:
        if old.status != 'SUCCESS' or new.status != 'SUCCESS':
            outcome = 'BOTH_FAILED' if old.status != 'SUCCESS' and new.status != 'SUCCESS' else (
                'OLD_FAILED' if old.status != 'SUCCESS' else 'NEW_FAILED')
            return ShadowComparison(outcome=outcome)
        a, b = old.result, new.result
        inventory_match = None if any(s.status == 'unknown' for s in
            [*a.inventory_status.values(), *b.inventory_status.values()]) else a.inventory_status == b.inventory_status
        flags = dict(product_ids_match=a.product_ids == b.product_ids,
            product_count_match=a.product_count == b.product_count,
            strategy_match=None if a.strategy is None or b.strategy is None else a.strategy == b.strategy,
            inventory_match=inventory_match, marketing_empty_match=a.marketing_empty == b.marketing_empty)
        reasons = [name for name,match in flags.items() if match is False]
        unavailable = [name for name,match in flags.items() if match is None]
        return ShadowComparison(outcome='MISMATCH' if reasons else 'INCONCLUSIVE' if unavailable else 'MATCH',
            **flags,mismatch_reasons=reasons,unavailable_metrics=unavailable)


class WorkflowShadowRunner:
    def __init__(self, *, old_supervisor: ReadOnlySupervisorPort,
                 new_workflow: ReadOnlyWorkflowPort, comparator: ResultComparator | None = None,
                 clock: Callable[[],float] = perf_counter):
        self.old, self.new = old_supervisor, new_workflow
        self.comparator = comparator if comparator is not None else ResultComparator()
        self.clock = clock

    async def _observe(self, port, branch, request):
        start = self.clock()
        executed = False
        replay = isinstance(port, (SupervisorResponseReplay,WorkflowResponseReplay))
        source = 'snapshot_replay' if replay else 'read_only_port'
        try:
            method = getattr(port, 'recommend_shadow' if branch == 'old' else 'execute_shadow', None)
            if not callable(method):
                source = 'unavailable'
                raise ShadowInputError('SHADOW_READ_ONLY_PORT_REQUIRED')
            executed = True
            value = await method(request.model_copy(deep=True))
            result = ShadowBranchResult(status='SUCCESS',result=_summary(value,branch),
                executed=True,source=source)
        except NodeCancelledError:
            raise
        except Exception as exc:
            # Failure evidence, never raw exception message, request, history or
            # original response. One branch's ordinary failure does not cancel its peer.
            result = ShadowBranchResult(status='OLD_FAILED' if branch == 'old' else 'NEW_FAILED',
                executed=executed,source=source,error_code=_safe_code(getattr(exc,'code',None)) or 'SHADOW_BRANCH_FAILED',
                error_type=type(exc).__name__[:128])
        return result, (self.clock()-start)*1000

    async def compare(self, request: WorkflowRequest) -> WorkflowShadowResult:
        if not isinstance(request,WorkflowRequest):
            raise ShadowInputError('SHADOW_INVALID_REQUEST')
        request = WorkflowRequest.model_validate(request.model_dump())
        started = self.clock()
        # Both requests are independent copies; no global monkeypatches, resource
        # rebinding, suppressed commits, database rollback tricks or production writes.
        tasks = [asyncio.create_task(self._observe(self.old,'old',request)),
                 asyncio.create_task(self._observe(self.new,'new',request))]
        try:
            (old, old_ms),(new,new_ms) = await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                if not task.done(): task.cancel()
            await asyncio.gather(*tasks,return_exceptions=True)
            raise  # cancellation is not mislabeled as OLD_FAILED / NEW_FAILED
        comparison_start = self.clock()
        comparison = self.comparator.compare(old,new)
        ended = self.clock()
        return WorkflowShadowResult(request_id=str(uuid4()),old_result=old,new_result=new,comparison=comparison,
            latency=ShadowLatency(old_ms=old_ms,new_ms=new_ms,comparison_ms=(ended-comparison_start)*1000,
                total_ms=(ended-started)*1000,new_minus_old_ms=new_ms-old_ms
                if old.status == new.status == 'SUCCESS' else None))
