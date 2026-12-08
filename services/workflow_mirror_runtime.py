"""Isolated mirror of captured structure, not production request interception.

All components injected. Built-in adapters only replay bound snapshots; custom
read_snapshot implementations still need source review (method names are not a
side-effect/security proof). NEVER adapt ordinary recommend/execute endpoints.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Callable, Protocol

from langgraph.errors import NodeCancelledError
from pydantic import ValidationError

from models.schemas import RecommendationResponse
from models.workflow_response import WorkflowResponse
from models.workflow_request import WorkflowRequest
from models.workflow_mirror_request import WorkflowMirrorRequest
from models.workflow_shadow_result import WorkflowShadowResult
from services.workflow_shadow_runner import (SupervisorResponseReplay, WorkflowResponseReplay, ShadowInputError)


class MirrorError(RuntimeError):
    success = False

    def __init__(self, code, *, request_id=None, failure_codes=None, shadow_result=None):
        self.code = self.error_code = code
        self.request_id = request_id
        self.failure_codes = tuple(failure_codes or [code])
        self.shadow_result = shadow_result
        super().__init__(code)  # never include query/user/history/raw exceptions


class LegacyReadPort(Protocol):
    async def read_snapshot(self, request: WorkflowMirrorRequest) -> RecommendationResponse: ...


class WorkflowReadPort(Protocol):
    async def read_snapshot(self, request: WorkflowMirrorRequest) -> WorkflowResponse: ...


class ShadowRunnerPort(Protocol):
    async def compare(self, request: WorkflowRequest) -> WorkflowShadowResult: ...


@dataclass(frozen=True)
class LegacyReadOutcome:
    response: RecommendationResponse | None = None
    failure: Exception | None = None  # internal cause; not serialized/logged


@dataclass(frozen=True)
class WorkflowReadOutcome:
    response: WorkflowResponse | None = None
    failure: Exception | None = None


class ShadowRunnerFactoryPort(Protocol):
    def bind(self, request: WorkflowRequest, *, legacy: LegacyReadOutcome,
             workflow: WorkflowReadOutcome) -> ShadowRunnerPort: ...


class LegacyReadAdapter:
    """Built-in pure replay adapter; accepts captured data, not a Supervisor."""
    def __init__(self, request: WorkflowMirrorRequest, response: RecommendationResponse):
        self._request = WorkflowMirrorRequest.model_validate(request.model_dump())
        self._response = RecommendationResponse.model_validate(response.model_dump(warnings=False)).model_copy(deep=True)
        if self._response.user_id != request.user_id:
            raise MirrorError('LEGACY_FAILED',request_id=request.request_id)

    async def read_snapshot(self, request):
        if request != self._request:
            raise ShadowInputError('SHADOW_MIRROR_REQUEST_MISMATCH')
        return self._response.model_copy(deep=True)


class WorkflowReadAdapter:
    """Built-in pure replay adapter; accepts captured data, not WorkflowService."""
    def __init__(self, request: WorkflowMirrorRequest, response: WorkflowResponse):
        self._request = WorkflowMirrorRequest.model_validate(request.model_dump())
        self._response = WorkflowResponse.model_validate(response.model_dump(warnings=False)).model_copy(deep=True)
        profile = self._response.context.user_profile
        if profile is not None and profile.user_id != request.user_id:
            raise MirrorError('WORKFLOW_FAILED',request_id=request.request_id)

    async def read_snapshot(self, request):
        if request != self._request:
            raise ShadowInputError('SHADOW_MIRROR_REQUEST_MISMATCH')
        return self._response.model_copy(deep=True)


class _FailedLegacySnapshot:
    async def recommend_shadow(self, request):
        raise ShadowInputError('SHADOW_MIRROR_LEGACY_FAILED')


class _FailedWorkflowSnapshot:
    async def execute_shadow(self, request):
        raise ShadowInputError('SHADOW_MIRROR_WORKFLOW_FAILED')


class SnapshotShadowRunnerFactory:
    """Per-request binding; runner builder must itself be injected by caller.

    The resulting latency measures snapshot comparison/replay, not preceding
    read_adapter duration or original production recommendation generation.
    """
    def __init__(self, *, runner_builder: Callable[...,ShadowRunnerPort]):
        self.builder = runner_builder

    def bind(self, request, *, legacy, workflow):
        old = SupervisorResponseReplay(request,legacy.response) if legacy.response is not None else _FailedLegacySnapshot()
        new = WorkflowResponseReplay(request,workflow.response) if workflow.response is not None else _FailedWorkflowSnapshot()
        return self.builder(old_supervisor=old,new_workflow=new)


class WorkflowMirrorRuntime:
    def __init__(self, *, legacy_read_adapter: LegacyReadPort, workflow_read_adapter: WorkflowReadPort,
                 shadow_runner_factory: ShadowRunnerFactoryPort):
        self.legacy, self.workflow, self.shadow_factory = legacy_read_adapter, workflow_read_adapter, shadow_runner_factory

    async def _legacy_snapshot(self,request):
        try:
            method = getattr(self.legacy,'read_snapshot',None)
            if not callable(method): raise ShadowInputError('SHADOW_READ_ONLY_PORT_REQUIRED')
            value = await method(request.model_copy(deep=True))
            if not isinstance(value,RecommendationResponse): raise ShadowInputError('SHADOW_INVALID_OLD_RESPONSE')
            value = RecommendationResponse.model_validate(value.model_dump(warnings=False))
            if value.user_id != request.user_id: raise ShadowInputError('SHADOW_REPLAY_USER_MISMATCH')
            return LegacyReadOutcome(response=value)
        except NodeCancelledError:
            raise
        except Exception as exc:
            return LegacyReadOutcome(failure=exc)

    async def _workflow_snapshot(self,request):
        try:
            method = getattr(self.workflow,'read_snapshot',None)
            if not callable(method): raise ShadowInputError('SHADOW_READ_ONLY_PORT_REQUIRED')
            value = await method(request.model_copy(deep=True))
            if not isinstance(value,WorkflowResponse): raise ShadowInputError('SHADOW_INVALID_NEW_RESPONSE')
            value = WorkflowResponse.model_validate(value.model_dump(warnings=False))
            profile = value.context.user_profile
            if profile is not None and profile.user_id != request.user_id:
                raise ShadowInputError('SHADOW_REPLAY_USER_MISMATCH')
            return WorkflowReadOutcome(response=value)
        except NodeCancelledError:
            raise
        except Exception as exc:
            return WorkflowReadOutcome(failure=exc)

    async def mirror(self, request: WorkflowMirrorRequest) -> WorkflowShadowResult:
        if not isinstance(request,WorkflowMirrorRequest):
            raise MirrorError('MIRROR_REQUEST_INVALID')
        try:
            request = WorkflowMirrorRequest.model_validate(request.model_dump())
        except ValidationError as exc:
            raise MirrorError('MIRROR_REQUEST_INVALID') from exc
        tasks = [asyncio.create_task(self._legacy_snapshot(request)),
                 asyncio.create_task(self._workflow_snapshot(request))]
        try:
            legacy,workflow = await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                if not task.done(): task.cancel()
            await asyncio.gather(*tasks,return_exceptions=True)
            raise
        failures = (['LEGACY_FAILED'] if legacy.failure is not None else []) + (
                    ['WORKFLOW_FAILED'] if workflow.failure is not None else [])
        try:
            common = WorkflowRequest(message=request.query,scene=request.scene,user_id=request.user_id,top_k=request.top_k)
            runner = self.shadow_factory.bind(common,legacy=legacy,workflow=workflow)
            evidence = await runner.compare(common)
            if not isinstance(evidence,WorkflowShadowResult): raise ShadowInputError('SHADOW_INVALID_RESULT')
            evidence = WorkflowShadowResult.model_validate({**evidence.model_dump(warnings=False),
                                                            'request_id':request.request_id})
            # Do not permit an injected comparator to relabel failed reads as success.
            if (legacy.failure is not None and evidence.old_result.status != 'OLD_FAILED') or (
                    workflow.failure is not None and evidence.new_result.status != 'NEW_FAILED'):
                raise ShadowInputError('SHADOW_FAILURE_EVIDENCE_MISMATCH')
        except NodeCancelledError:
            raise
        except Exception as exc:
            raise MirrorError('SHADOW_FAILED',request_id=request.request_id,
                              failure_codes=[*failures,'SHADOW_FAILED']) from exc
        # Typed responses can themselves contain Agent failure outcomes.
        if evidence.old_result.status == 'OLD_FAILED' and 'LEGACY_FAILED' not in failures:
            failures.append('LEGACY_FAILED')
        if evidence.new_result.status == 'NEW_FAILED' and 'WORKFLOW_FAILED' not in failures:
            failures.append('WORKFLOW_FAILED')
        if failures:
            error = MirrorError(failures[0],request_id=request.request_id,
                                failure_codes=failures,shadow_result=evidence)
            raise error from (legacy.failure or workflow.failure)
        return evidence  # MATCH/MISMATCH/INCONCLUSIVE are observations, not cutover decisions
