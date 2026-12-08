"""Internal, privacy-bounded plan validation contracts; no public API changes."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from models.planner_schema import ExecutionPlan
from models.query_workflow_context import HomepageExecutionPlan

PlanViolationCode = Literal['UNKNOWN_PLAN_STEP', 'INVALID_STEP_ORDER',
    'MISSING_PRODUCT_DEPENDENCY', 'MISSING_ORDER_DEPENDENCY', 'DUPLICATE_PLAN_STEP',
    'EMPTY_EXECUTION_PLAN', 'INTENT_PLAN_MISMATCH', 'PLAN_TOO_COMPLEX', 'PLAN_SCHEMA_ERROR']
GuardStep = Literal['PRODUCT_RETRIEVAL', 'INVENTORY_CHECK', 'MARKETING_GENERATION',
                    'ORDER', 'ORDER_CREATE', 'UNKNOWN']
ViolationMessage = Literal['Unknown plan step.', 'Invalid step order.',
    'Missing product dependency.', 'Missing order dependencies.', 'Duplicate plan step.',
    'Execution plan is empty.', 'Intent and plan are inconsistent.',
    'Execution plan exceeds step limit.', 'Execution plan schema is invalid.']


class ExecutionPlanViolation(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    violation_code: PlanViolationCode
    step: GuardStep | None = None
    message: ViolationMessage


class ValidatedExecutionPlan(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    # Executor needs the original typed intent, but diagnostics must NEVER
    # serialize/repr its raw query or user context. Request-local only.
    plan: HomepageExecutionPlan | ExecutionPlan = Field(exclude=True, repr=False)
    task_type: Literal['RECOMMEND']
    steps: tuple[GuardStep, ...] = Field(min_length=1, max_length=10)


class ExecutionPlanGuardResult(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    success: bool
    validated_plan: ValidatedExecutionPlan | None = None
    error_code: PlanViolationCode | None = None
    violations: list[ExecutionPlanViolation] = Field(default_factory=list, max_length=32)

    @model_validator(mode='after')
    def consistent_result(self):
        if self.success:
            if self.validated_plan is None or self.error_code is not None or self.violations:
                raise ValueError('PLAN_GUARD_INVALID_SUCCESS')
        elif (self.validated_plan is not None or not self.violations
              or self.error_code != self.violations[0].violation_code):
            raise ValueError('PLAN_GUARD_INVALID_FAILURE')
        return self
