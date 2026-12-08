"""Untrusted plan suggestions and server admission receipts, never tools."""
from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

CapabilityName = Annotated[str, Field(pattern=r'^[A-Z][A-Z0-9_]{0,63}$')]
Names = Annotated[list[CapabilityName], Field(max_length=10)]
PlannerErrorCode = Literal['LLM_PLAN_JSON_INVALID', 'LLM_PLAN_SCHEMA_INVALID',
    'LLM_PLAN_TIMEOUT', 'LLM_PLAN_API_ERROR', 'LLM_PLAN_UNKNOWN_ERROR']


class PlannerContract(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True, revalidate_instances='always')


class PlannerProposal(PlannerContract):
    proposal_id: str = Field(pattern=r'^[A-Za-z0-9_-]{1,64}$')
    task_type: Literal['recommend', 'clarification', 'unknown']
    required_capabilities: Names
    optional_capabilities: Names
    need_clarification: bool
    clarification_reason: str | None = Field(min_length=1, max_length=256)
    reasoning_summary: str = Field(min_length=1, max_length=512)
    # Cross-field policy is deliberately checked by PlannerGuard. Unknown but
    # well-formatted names reach that Guard; this schema does not authorize them.


class PlannerObservation(PlannerContract):
    case_id: str = Field(pattern=r'^[A-Za-z0-9_-]{1,64}$')
    json_valid: bool | None
    schema_valid: bool | None
    proposal_available: bool
    error_code: PlannerErrorCode | None

    @model_validator(mode='after')
    def consistent(self):
        if self.proposal_available != (self.json_valid is True and self.schema_valid is True and self.error_code is None):
            raise ValueError('PLANNER_OBSERVATION_INCONSISTENT')
        if self.schema_valid is not None and self.json_valid is not True:
            raise ValueError('PLANNER_SCHEMA_NOT_ATTEMPTED')
        return self


Cause = Literal['UNKNOWN_CAPABILITY', 'INVALID_DEPENDENCY_ORDER',
    'MISSING_REQUIRED_CAPABILITY', 'INTENT_PLAN_MISMATCH', 'DUPLICATE_CAPABILITY',
    'PLAN_TOO_COMPLEX', 'INVALID_CLARIFICATION_STATE', 'INVALID_PROPOSAL_SCHEMA',
    'INVALID_INTENT', 'INVALID_REGISTRY', 'UNSUPPORTED_OPTIONAL_CAPABILITY', 'NEEDS_CLARIFICATION']


class PlannerViolation(PlannerContract):
    code: Cause
    step: CapabilityName | None = None


class ValidatedPlanProposal(PlannerContract):
    proposal_id: str = Field(pattern=r'^[A-Za-z0-9_-]{1,64}$')
    registry_version: str = Field(pattern=r'^[a-z][a-z0-9_]{0,63}$')
    manifest_hash: str = Field(pattern=r'^[a-f0-9]{64}$')
    intent_fingerprint: str = Field(pattern=r'^[a-f0-9]{64}$')
    capability_names: tuple[Annotated[str, Field(pattern=r'^[a-z][a-z0-9_]{0,63}$')], ...] = Field(min_length=1, max_length=10)


class PlannerGuardResult(PlannerContract):
    success: bool
    validated_plan_proposal: ValidatedPlanProposal | None
    violations: list[PlannerViolation] = Field(max_length=32)
    error_code: Literal['PLANNER_GUARD_FAILED', 'PLANNER_NEEDS_CLARIFICATION'] | None
    needs_clarification: bool = False

    @model_validator(mode='after')
    def consistent(self):
        if self.success:
            if self.validated_plan_proposal is None or self.violations or self.error_code or self.needs_clarification:
                raise ValueError('PLANNER_GUARD_SUCCESS_INCONSISTENT')
        elif self.validated_plan_proposal is not None or not self.violations or self.error_code is None:
            raise ValueError('PLANNER_GUARD_FAILURE_CONTAINS_PLAN')
        if self.needs_clarification != (self.error_code == 'PLANNER_NEEDS_CLARIFICATION'):
            raise ValueError('PLANNER_CLARIFICATION_CODE_MISMATCH')
        return self


class PlannerValidationError(ValueError):
    def __init__(self, result: PlannerGuardResult):
        self.code = self.error_code = result.error_code
        self.stage = 'PLANNER'
        self.cause_code = result.violations[0].code
        self.result = result
        super().__init__(f'{self.code}: {self.cause_code}')
