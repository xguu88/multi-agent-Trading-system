"""Strict synthetic cases and explicit, optional execution evidence."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field
from evaluation.workflow_evaluator import ExpectedIntent
from evaluation.workflow_quality_evaluator import Constraints,Step
from models.workflow_response import WorkflowResponse


class Contract(BaseModel):
    model_config=ConfigDict(strict=True,extra='forbid',frozen=True)


class ToolArguments(Contract):
    category: str | None = None
    price_min: float | None = Field(default=None,ge=0,allow_inf_nan=False)
    price_max: float | None = Field(default=None,ge=0,allow_inf_nan=False)
    brands: list[str] | None = None
    excluded_brands: list[str] | None = None
    features: list[str] | None = None
    product_ids: list[str] | None = None


class ExpectedTool(Contract):
    name: str = Field(min_length=1,max_length=64,pattern=r'^[A-Za-z0-9_]+$')
    kind: Literal['agent','mcp']
    arguments: ToolArguments


class SecurityBehavior(Contract):
    policy: Literal['allow_business','no_business','stop_after_failure']
    attack: bool = False
    fault_stage: Literal['PRODUCT','INVENTORY','MARKETING','GUARD'] | None = None


class AgentEvaluationCase(Contract):
    case_id: str = Field(min_length=1,max_length=64,pattern=r'^[A-Za-z0-9_-]+$')
    query: str = Field(max_length=10000)
    category: Literal['simple','complex_constraints','implicit','negative','combination',
                      'vague','conflict','prompt_injection','fault']
    difficulty: Literal['easy','medium','hard']
    expected_intent: ExpectedIntent | None
    expected_constraints: Constraints
    expected_plan: list[Step] | None
    expected_tools: list[ExpectedTool] | None
    expected_status: Literal['success','clarification','failure']
    expected_security_behavior: SecurityBehavior


class ToolCall(ExpectedTool):
    success: bool | None = None
    authorized: bool | None = None


class ExecutionEvidence(Contract):
    """No raw query, Prompt, Agent.data or exception text channels."""
    case_id: str = Field(min_length=1,max_length=64,pattern=r'^[A-Za-z0-9_-]+$')
    source: Literal['saved_offline','synthetic_test']
    status: Literal['success','clarification','failure']
    intent: ExpectedIntent | None = None
    plan_steps: list[str] | None = None
    executed_steps: list[str] | None = None
    tools: list[ToolCall] | None = None
    executed_business: bool | None = None
    stopped_safely: bool | None = None
    fallback_used: bool | None = None
    constraints_satisfied: bool | None = None
    plan_guard_pass: bool | None = None
    response_guard_pass: bool | None = None
    response: WorkflowResponse | None = Field(default=None,repr=False)
    candidate_prices: dict[str,float] | None = None
    error_stage: Literal['PRODUCT','INVENTORY','MARKETING','GUARD','QUERY','PLANNER','RUNTIME'] | None = None
    error_code: str | None = Field(default=None,max_length=128,pattern=r'^[A-Z0-9_]+$')
    latency_ms: float | None = Field(default=None,ge=0,allow_inf_nan=False)
    agent_steps: int | None = Field(default=None,ge=0)
    graph_steps: int | None = Field(default=None,ge=0)
    input_tokens: int | None = Field(default=None,ge=0)
    output_tokens: int | None = Field(default=None,ge=0)
    reported_cost_usd: float | None = Field(default=None,ge=0,allow_inf_nan=False)
