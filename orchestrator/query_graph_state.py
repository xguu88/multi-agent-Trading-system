"""Explicit request-local state for the isolated, mock-only executor."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from models.planner_schema import ExecutionPlan, validate_intent
from models.query_intent_schema import ValidatedUserIntent
from models.query_workflow_context import QueryWorkflowContext
from models.workflow_execution_context import WorkflowExecutionContext, validate_execution_context
from models.workflow_response import WorkflowResponse, MemoryUpdateEvent, WorkflowMemoryStatus


MOCK_OUTPUTS = {
    'PRODUCT_RETRIEVAL': ('products', 'PENDING_PRODUCT_RETRIEVAL'),
    'INVENTORY_CHECK': ('inventory', 'PENDING_INVENTORY_CHECK'),
    'MARKETING_GENERATION': ('marketing', 'PENDING_MARKETING'),
}


class QueryGraphState(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', revalidate_instances='always')
    intent: ValidatedUserIntent
    plan: ExecutionPlan
    current_step: str | None = None
    completed_steps: list[str] = Field(default_factory=list, max_length=3)
    results: dict[str, Any] = Field(default_factory=dict)
    error: str | None = Field(default=None, max_length=128)
    context: WorkflowExecutionContext = Field(default_factory=WorkflowExecutionContext)
    # Internal hint for injected readers, NEVER an authenticated principal.
    user_id: str | None = Field(default=None, min_length=1, max_length=64)
    response: WorkflowResponse | None = None
    memory_load_status: WorkflowMemoryStatus = 'NOT_LOADED'
    memory_update_pending: bool = False
    memory_update_event: MemoryUpdateEvent | None = None

    @model_validator(mode='after')
    def lifecycle_contract(self):
        if self.memory_load_status == 'UPDATE_PENDING':
            raise ValueError('WORKFLOW_MEMORY_LOAD_STATUS_INVALID')
        if self.memory_update_pending != (self.memory_update_event is not None):
            raise ValueError('WORKFLOW_MEMORY_PENDING_EVENT_MISMATCH')
        if self.response is not None or self.memory_update_pending:
            if self.error is not None or self.completed_steps != [step.step_name.value for step in self.plan.steps]:
                raise ValueError('WORKFLOW_LIFECYCLE_REQUIRES_COMPLETION')
        if self.response is not None:
            if self.response.context != self.context:
                raise ValueError('WORKFLOW_RESPONSE_STATE_CONTEXT_MISMATCH')
            expected = 'UPDATE_PENDING' if self.memory_update_pending else self.memory_load_status
            if self.response.memory_status != expected:
                raise ValueError('WORKFLOW_RESPONSE_MEMORY_STATUS_MISMATCH')
        return self

    @field_validator('context', mode='before')
    @classmethod
    def recheck_context(cls, value):
        return validate_execution_context(value) if isinstance(value, QueryWorkflowContext) else value

    @property
    def user_profile(self):
        return self.context.user_profile

    @property
    def strategy(self):
        return self.context.strategy

    @property
    def top_k(self):
        return self.context.top_k

    @field_validator('intent', mode='before')
    @classmethod
    def recheck_intent(cls, value):
        return validate_intent(value) if isinstance(value, ValidatedUserIntent) else value

    @model_validator(mode='after')
    def explicit_progress(self):
        if self.intent.model_dump() != self.plan.intent.model_dump():
            raise ValueError('GRAPH_INTENT_PLAN_MISMATCH')
        planned = [step.step_name.value for step in self.plan.steps]
        if self.completed_steps != planned[:len(self.completed_steps)]:
            raise ValueError('GRAPH_INVALID_COMPLETED_STEPS')
        if self.current_step is not None:
            if not self.completed_steps or self.current_step != self.completed_steps[-1]:
                raise ValueError('GRAPH_INVALID_CURRENT_STEP')
        expected = dict(MOCK_OUTPUTS[name] for name in self.completed_steps)
        # This stage publishes only simulation markers, never stock/product facts.
        if self.results != expected:
            raise ValueError('GRAPH_INVALID_MOCK_RESULTS')
        return self
