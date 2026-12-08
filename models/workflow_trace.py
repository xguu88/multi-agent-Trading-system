"""Bounded public execution metadata, not user facts or internal Agent output."""
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from models.planner_schema import StepName

TraceStage = Literal['QUERY', 'PLANNER', 'AGENT', 'WORKFLOW']
TraceOutcome = Literal['empty', 'running', 'success', 'failure', 'clarification']
TraceScope = Literal['empty', 'workflow_boundary', 'agent_boundaries_and_graph_completion']
TraceNodeName = Literal['WORKFLOW', 'QUERY', 'PLANNER', 'GRAPH',
                        'PRODUCT_RETRIEVAL', 'INVENTORY_CHECK', 'MARKETING_GENERATION']


class IntentTraceSummary(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    categories_count: int = Field(ge=0, le=16)
    brands_count: int = Field(ge=0, le=16)
    excluded_brands_count: int = Field(ge=0, le=16)
    positive_features_count: int = Field(ge=0, le=16)
    negative_features_count: int = Field(ge=0, le=16)
    has_price_min: bool
    has_price_max: bool
    has_occasion: bool
    needs_clarification: bool
    source: Literal['RULE', 'LLM', 'HYBRID'] | None = None


class WorkflowTraceNode(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    node: TraceNodeName
    status: Literal['START', 'SUCCESS', 'FAILED', 'CLARIFICATION', 'NOT_RUN', 'UNKNOWN']


class WorkflowTrace(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    request_id: str = Field(default_factory=lambda: str(uuid4()), pattern=r'^[0-9a-f-]{36}$')
    intent_summary: IntentTraceSummary | None = None
    plan_steps: list[StepName] = Field(default_factory=list, max_length=4)
    node_status: list[WorkflowTraceNode] = Field(default_factory=list, max_length=7)
    latency_ms: float = Field(default=0., ge=0, allow_inf_nan=False)
    error_stage: TraceStage | None = None
    status: TraceOutcome = 'empty'
    observation_scope: TraceScope = 'empty'
