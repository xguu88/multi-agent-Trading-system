"""Untrusted extraction proposal, NOT an execution-authorized user intent."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Term = Annotated[str, Field(min_length=1, max_length=128)]
Terms = Annotated[list[Term], Field(max_length=16)]
Money = Annotated[int | float, Field(ge=0, allow_inf_nan=False)]
ErrorCode = Literal['LLM_JSON_INVALID', 'LLM_SCHEMA_INVALID', 'LLM_TIMEOUT',
                    'LLM_API_ERROR', 'UNKNOWN_ERROR']


class ProposalModel(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)


class HardConstraints(ProposalModel):
    price_min: Money | None = None
    price_max: Money | None = None
    brands: Terms = Field(default_factory=list)
    excluded_brands: Terms = Field(default_factory=list)

    @field_validator('brands', 'excluded_brands')
    @classmethod
    def nonblank(cls, values):
        if any(not v.strip() for v in values):
            raise ValueError('EMPTY_TERM')
        return values

    @model_validator(mode='after')
    def relationships(self):
        if self.price_min is not None and self.price_max is not None and self.price_min > self.price_max:
            raise ValueError('PRICE_RANGE_CONFLICT')
        if {v.casefold() for v in self.brands} & {v.casefold() for v in self.excluded_brands}:
            raise ValueError('BRAND_CONFLICT')
        return self


class LLMIntentProposal(ProposalModel):
    task_type: Literal['recommend', 'clarification', 'unknown']
    categories: Terms
    hard_constraints: HardConstraints
    soft_preferences: Terms = Field(default_factory=list)
    negative_constraints: Terms = Field(default_factory=list)
    occasion: Terms = Field(default_factory=list)
    need_clarification: bool = False
    clarification_reason: str | None = Field(default=None, min_length=1, max_length=256)
    source: Literal['LLM'] = 'LLM'
    # Omitted confidence means uncalibrated, not a fabricated positive confidence.
    confidence: float = Field(default=0.0, ge=0, le=1, allow_inf_nan=False)

    @field_validator('categories', 'soft_preferences', 'negative_constraints', 'occasion')
    @classmethod
    def nonblank(cls, values):
        if any(not v.strip() for v in values):
            raise ValueError('EMPTY_TERM')
        return values

    @model_validator(mode='after')
    def clarification(self):
        if self.need_clarification != (self.clarification_reason is not None):
            raise ValueError('CLARIFICATION_REASON_MISMATCH')
        if self.task_type == 'clarification' and not self.need_clarification:
            raise ValueError('CLARIFICATION_REQUIRED')
        return self


class LLMIntentObservation(ProposalModel):
    case_id: str = Field(min_length=1, max_length=64, pattern=r'^[A-Za-z0-9_-]+$')
    json_valid: bool | None
    schema_valid: bool | None
    error_code: ErrorCode | None
    proposal_available: bool

    @model_validator(mode='after')
    def consistent(self):
        if self.proposal_available != (self.json_valid is True and self.schema_valid is True and self.error_code is None):
            raise ValueError('OBSERVATION_INCONSISTENT')
        if self.schema_valid is not None and self.json_valid is not True:
            raise ValueError('SCHEMA_NOT_ATTEMPTED')
        return self
