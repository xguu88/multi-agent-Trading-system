"""Injected context ports only. No storage, LLM, exposure writes or routing."""
from __future__ import annotations

from typing import Literal, Protocol

from pydantic import ValidationError

from models.schemas import UserProfile
from models.workflow_execution_context import WorkflowExecutionContext
from .query_graph_state import QueryGraphState


class MemoryContextPort(Protocol):
    # Caller must bind identity/session to its own trusted resolver. This module
    # neither authenticates users nor constructs a production memory service.
    async def get_user_profile(self, state: QueryGraphState) -> UserProfile | None: ...


class ExperimentContextPort(Protocol):
    async def resolve_strategy(self, state: QueryGraphState) -> Literal['relevance', 'value'] | None: ...


class WorkflowContextNodeError(ValueError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def _snapshot(state):
    if not isinstance(state, QueryGraphState):
        raise WorkflowContextNodeError('WORKFLOW_CONTEXT_INVALID_STATE')
    # Preserve runtime subclass and its stricter Agent payload validation.
    return type(state).model_validate(state.model_dump(warnings=False))


def _before_business(state):
    if state.completed_steps or state.current_step is not None or state.error is not None:
        raise WorkflowContextNodeError('WORKFLOW_CONTEXT_NODE_OUT_OF_ORDER')


def _update(state, changes, code):
    try:
        context = WorkflowExecutionContext.model_validate({**state.context.model_dump(), **changes})
    except ValidationError as exc:
        # Stable public code; raw resolver payloads are never logged here.
        raise WorkflowContextNodeError(code) from exc
    return type(state).model_validate({**state.model_dump(), 'context':context})


class MemoryContextNode:
    def __init__(self, memory_service: MemoryContextPort | None = None):
        self.memory_service = memory_service

    async def execute(self, state: QueryGraphState) -> QueryGraphState:
        state = _snapshot(state)
        _before_business(state)
        profile = None if self.memory_service is None else await self.memory_service.get_user_profile(
            state.model_copy(deep=True))
        if profile is not None and not isinstance(profile, UserProfile):
            raise WorkflowContextNodeError('WORKFLOW_MEMORY_PROFILE_INVALID')
        return _update(state, {'user_profile':profile}, 'WORKFLOW_MEMORY_PROFILE_INVALID')

    async def __call__(self, state):
        # No base-state input annotation here: LangGraph must use the configured
        # graph State, not coerce runtime Agent payloads into the mock State.
        return {'context': (await self.execute(state)).context.model_dump()}


class ExperimentContextNode:
    def __init__(self, resolver: ExperimentContextPort | None = None):
        self.resolver = resolver

    async def execute(self, state: QueryGraphState) -> QueryGraphState:
        state = _snapshot(state)
        _before_business(state)
        strategy = state.strategy if self.resolver is None else await self.resolver.resolve_strategy(
            state.model_copy(deep=True))
        return _update(state, {'strategy':strategy}, 'WORKFLOW_EXPERIMENT_STRATEGY_INVALID')

    async def __call__(self, state):
        return {'context': (await self.execute(state)).context.model_dump()}


class ResponseContextNode:
    async def execute(self, state: QueryGraphState) -> QueryGraphState:
        state = _snapshot(state)
        if state.error is not None:
            return _update(state, {'exposure_pending':False}, 'WORKFLOW_RESPONSE_CONTEXT_INVALID')
        if state.completed_steps != [step.step_name.value for step in state.plan.steps]:
            raise WorkflowContextNodeError('WORKFLOW_RESPONSE_INCOMPLETE')
        # Merely a request-local placeholder, not an exposure ID, valid business
        # attribution, acknowledgement, or permission to write to storage.
        return _update(state, {'exposure_pending':True}, 'WORKFLOW_RESPONSE_CONTEXT_INVALID')

    async def __call__(self, state):
        return {'context': (await self.execute(state)).context.model_dump()}
