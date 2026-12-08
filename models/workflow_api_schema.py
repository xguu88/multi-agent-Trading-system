"""Isolated HTTP contracts; deliberately exclude internal Workflow context."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from models.planner_schema import ExecutionPlan
from models.query_intent_schema import ValidatedUserIntent
from models.schemas import Product, PublicMarketingCopy, StockState
from models.workflow_trace import WorkflowTrace


class WorkflowChatRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    query: str = Field(min_length=1, max_length=2000)
    user_id: str | None = Field(default=None, min_length=1, max_length=64)

    @field_validator('query', 'user_id')
    @classmethod
    def nonblank(cls, value):
        if value is not None and not value.strip():
            raise ValueError('WORKFLOW_CHAT_EMPTY_TEXT')
        return value  # Preserve full legitimate query, not a stripped/truncated version.


class PublicWorkflowResponse(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    products: list[Product] = Field(default_factory=list, max_length=20)
    marketing: list[PublicMarketingCopy] = Field(default_factory=list, max_length=20)
    inventory_status: dict[str, StockState] = Field(default_factory=dict)
    strategy: Literal['relevance', 'value'] | None = None


class WorkflowChatResponse(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    success: bool
    intent: ValidatedUserIntent | None = None
    plan: ExecutionPlan | None = None
    response: PublicWorkflowResponse | None = None
    error_code: Literal['QUERY_ERROR', 'PLANNER_ERROR', 'WORKFLOW_ERROR', 'AGENT_ERROR'] | None = None
    trace: WorkflowTrace | None = None
    status: Literal['success', 'clarification', 'failure']
    needs_clarification: bool = False
    clarification_question: str | None = Field(default=None, min_length=1, max_length=256)

    @model_validator(mode='after')
    def consistent_outcome(self):
        if self.success != (self.status == 'success'):
            raise ValueError('WORKFLOW_CHAT_SUCCESS_STATUS_MISMATCH')
        if self.success and (self.response is None or self.error_code is not None):
            raise ValueError('WORKFLOW_CHAT_SUCCESS_REQUIRES_RESPONSE')
        if not self.success and (self.response is not None or self.error_code is None):
            raise ValueError('WORKFLOW_CHAT_FAILURE_REQUIRES_CODE')
        if self.needs_clarification != (self.status == 'clarification'):
            raise ValueError('WORKFLOW_CHAT_CLARIFICATION_STATUS_MISMATCH')
        if self.needs_clarification != (self.clarification_question is not None):
            raise ValueError('WORKFLOW_CHAT_CLARIFICATION_REQUIRES_QUESTION')
        return self
