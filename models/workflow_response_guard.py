"""Bounded internal Guard contracts; not an expansion of the HTTP DTO."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from models.workflow_response import WorkflowResponse

GuardCode = Literal['PRODUCT_NOT_IN_CANDIDATE', 'INVALID_PRODUCT_DATA',
    'PRODUCT_PRICE_MISMATCH', 'OUT_OF_STOCK_PRODUCT', 'INVALID_MARKETING_CONTENT',
    'RESULT_LIMIT_EXCEEDED', 'RESPONSE_SCHEMA_ERROR', 'CANDIDATE_EVIDENCE_INVALID']


class GuardViolation(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    code: GuardCode
    product_id: str | None = Field(default=None, min_length=1, max_length=64)
    field: Literal['products', 'product_id', 'name', 'category', 'price',
                   'inventory_status', 'marketing', 'top_k', 'response']


class RankedCandidate(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    product_id: str = Field(min_length=1, max_length=64)
    price: float = Field(ge=0, allow_inf_nan=False)


class ValidatedWorkflowResponse(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    response: WorkflowResponse


class ResponseGuardResult(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    success: bool
    error_code: GuardCode | None = None
    violations: list[GuardViolation] = Field(default_factory=list, max_length=128)
    validated_response: ValidatedWorkflowResponse | None = None

    @model_validator(mode='after')
    def consistent_result(self):
        if self.success:
            if self.error_code is not None or self.violations or self.validated_response is None:
                raise ValueError('GUARD_INVALID_SUCCESS')
        elif (not self.violations or self.validated_response is not None
              or self.error_code != self.violations[0].code):
            raise ValueError('GUARD_INVALID_FAILURE')
        return self
