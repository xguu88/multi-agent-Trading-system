"""Isolated admission result. Failure can never carry an executable intent."""
from typing import Literal

from pydantic import ConfigDict, Field, field_validator, model_validator

from models.llm_intent_schema import ProposalModel, Terms
from models.query_intent_schema import ValidatedUserIntent

ViolationCode = Literal[
    'INVALID_TASK_TYPE', 'UNSUPPORTED_TASK', 'UNKNOWN_CATEGORY',
    'INVALID_PRICE_CONSTRAINT', 'CONFLICTING_BRAND_CONSTRAINT',
    'INVALID_CLARIFICATION_STATE', 'INVALID_PROPOSAL_SCHEMA',
    'INVALID_REQUEST', 'UNMAPPABLE_NEGATIVE_CONSTRAINT',
    'INVALID_TERM_CONSTRAINT', 'NEEDS_CLARIFICATION',
]
GuardErrorCode = Literal['INTENT_GUARD_FAILED', 'INTENT_NEEDS_CLARIFICATION']


class GuardContract(ProposalModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True,
                              revalidate_instances='always')


class IntentMetadata(GuardContract):
    source: Literal['LLM'] = 'LLM'
    soft_preferences: Terms
    occasion: Terms


class IntentViolation(GuardContract):
    code: ViolationCode
    # Closed labels only; never insert original values or validation messages.
    field: Literal['proposal', 'request', 'task_type', 'categories', 'price',
                   'brands', 'features', 'clarification']


class IntentGuardObservation(GuardContract):
    case_id: str = Field(min_length=1, max_length=64, pattern=r'^[A-Za-z0-9_-]+$')
    proposal_available: bool
    guard_pass: bool
    error_code: GuardErrorCode | None

    @model_validator(mode='after')
    def consistent(self):
        if self.guard_pass and (not self.proposal_available or self.error_code is not None):
            raise ValueError('GUARD_OBSERVATION_INCONSISTENT')
        if not self.guard_pass and self.error_code is None:
            raise ValueError('GUARD_OBSERVATION_ERROR_REQUIRED')
        return self


class IntentGuardResult(GuardContract):
    success: bool
    violations: list[IntentViolation] = Field(max_length=16)
    validated_intent: ValidatedUserIntent | None
    error_code: GuardErrorCode | None
    metadata: IntentMetadata | None
    needs_clarification: bool = False
    clarification_reason: str | None = Field(default=None, min_length=1, max_length=256)
    observation: IntentGuardObservation

    @field_validator('validated_intent')
    @classmethod
    def revalidate_intent(cls, value):
        if value is not None:
            return ValidatedUserIntent.model_validate(value.model_dump(warnings=False))
        return None

    @model_validator(mode='after')
    def consistency(self):
        if self.success:
            if (self.validated_intent is None or self.metadata is None or self.violations
                    or self.error_code is not None or self.needs_clarification
                    or self.clarification_reason is not None):
                raise ValueError('GUARD_SUCCESS_INCONSISTENT')
            if (not self.validated_intent.categories or self.validated_intent.needs_clarification
                    or self.validated_intent.source != 'LLM'
                    or self.validated_intent.positive_features
                    or self.validated_intent.negative_features
                    or self.validated_intent.occasion is not None):
                raise ValueError('GUARD_UNSAFE_INTENT')
        else:
            if self.validated_intent is not None or self.metadata is not None:
                raise ValueError('GUARD_FAILURE_CONTAINS_INTENT')
            if self.error_code is None or not self.violations:
                raise ValueError('GUARD_FAILURE_ERROR_REQUIRED')
        if self.needs_clarification != (self.clarification_reason is not None):
            raise ValueError('GUARD_CLARIFICATION_INCONSISTENT')
        if self.needs_clarification != (self.error_code == 'INTENT_NEEDS_CLARIFICATION'):
            raise ValueError('GUARD_CLARIFICATION_CODE_MISMATCH')
        if self.observation.guard_pass != self.success or self.observation.error_code != self.error_code:
            raise ValueError('GUARD_OBSERVATION_RESULT_MISMATCH')
        return self


class IntentValidationError(ValueError):
    """Stable public code and safe cause; old converter code remains an alias."""
    def __init__(self, result: IntentGuardResult):
        self.code = self.error_code = result.error_code
        self.stage = 'QUERY'
        self.cause_code = result.violations[0].code
        self.result = result
        aliases = {
            'UNKNOWN_CATEGORY': 'INTENT_ADAPTER_CATEGORY_UNMAPPED',
            'UNMAPPABLE_NEGATIVE_CONSTRAINT': 'INTENT_ADAPTER_NEGATIVE_UNMAPPED',
            'UNSUPPORTED_TASK': 'INTENT_ADAPTER_NON_ACTIONABLE',
            'NEEDS_CLARIFICATION': 'INTENT_ADAPTER_NON_ACTIONABLE',
        }
        self.compatibility_code = aliases.get(self.cause_code)
        super().__init__(' '.join(v for v in (self.code, self.cause_code, self.compatibility_code) if v))
