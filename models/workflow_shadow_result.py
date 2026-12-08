"""Bounded comparison evidence, deliberately not raw recommendation responses."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from models.schemas import StockState


class ShadowModel(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True, revalidate_instances='always')


class ShadowRecommendationSummary(ShadowModel):
    product_ids: list[str] = Field(max_length=20)
    product_count: int = Field(ge=0, le=20)
    strategy: Literal['relevance', 'value'] | None = None
    inventory_status: dict[str, StockState]
    marketing_empty: bool
    degraded: bool = False
    reported_latency_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    @model_validator(mode='after')
    def consistent_summary(self):
        if self.product_count != len(self.product_ids) or len(set(self.product_ids)) != self.product_count:
            raise ValueError('SHADOW_INVALID_PRODUCT_SUMMARY')
        if set(self.product_ids) != set(self.inventory_status):
            raise ValueError('SHADOW_INVALID_INVENTORY_SUMMARY')
        return self


class ShadowBranchResult(ShadowModel):
    status: Literal['SUCCESS', 'OLD_FAILED', 'NEW_FAILED']
    result: ShadowRecommendationSummary | None = None
    executed: bool
    source: Literal['snapshot_replay', 'read_only_port', 'unavailable']
    error_code: str | None = Field(default=None, max_length=128)
    error_type: str | None = Field(default=None, max_length=128)

    @model_validator(mode='after')
    def consistent_branch(self):
        if self.status == 'SUCCESS':
            if self.result is None or self.error_code is not None or not self.executed:
                raise ValueError('SHADOW_INVALID_SUCCESS')
        elif self.result is not None or self.error_code is None:
            raise ValueError('SHADOW_INVALID_FAILURE')
        return self


class ShadowComparison(ShadowModel):
    outcome: Literal['MATCH','MISMATCH','INCONCLUSIVE','OLD_FAILED','NEW_FAILED','BOTH_FAILED']
    product_ids_match: bool | None = None  # ordered identity comparison
    product_count_match: bool | None = None
    strategy_match: bool | None = None
    inventory_match: bool | None = None
    marketing_empty_match: bool | None = None
    mismatch_reasons: list[str] = Field(default_factory=list, max_length=5)
    unavailable_metrics: list[str] = Field(default_factory=list, max_length=2)


class ShadowLatency(ShadowModel):
    measurement: Literal['shadow_port_wall_clock'] = 'shadow_port_wall_clock'
    old_ms: float = Field(ge=0, allow_inf_nan=False)
    new_ms: float = Field(ge=0, allow_inf_nan=False)
    comparison_ms: float = Field(ge=0, allow_inf_nan=False)
    total_ms: float = Field(ge=0, allow_inf_nan=False)
    new_minus_old_ms: float | None = Field(default=None, allow_inf_nan=False)


class WorkflowShadowResult(ShadowModel):
    request_id: str = Field(min_length=1, max_length=64)
    old_result: ShadowBranchResult
    new_result: ShadowBranchResult
    comparison: ShadowComparison
    latency: ShadowLatency

    @model_validator(mode='after')
    def branch_identity(self):
        if self.old_result.status == 'NEW_FAILED' or self.new_result.status == 'OLD_FAILED':
            raise ValueError('SHADOW_BRANCH_IDENTITY_MISMATCH')
        return self
