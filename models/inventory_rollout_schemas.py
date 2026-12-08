"""Isolated shadow observations, never a production API response contract."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator
from models.schemas import InventoryResult, StockState


class InventoryRolloutConfig(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    enabled: bool = False
    percentage: int = Field(default=0, ge=0, le=100)
    shadow_timeout_ms: int = Field(default=5000, ge=1, le=60_000)


class InventoryRolloutObservation(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    present: bool
    stock: int | None = Field(ge=0)
    available: bool
    status: Literal['confirmed_in_stock', 'degraded_in_stock', 'out_of_stock', 'unknown'] | None
    source: Literal['database', 'redis', 'product_stock', 'mcp_unspecified', 'unknown'] | None

    @model_validator(mode='after')
    def validate_known_state(self):
        if self.present:
            StockState(stock=self.stock, status=self.status, source=self.source)
            if self.available and (self.stock is None or self.stock <= 0):
                raise ValueError('ROLLOUT_AVAILABLE_STATE_INVALID')
        elif self.stock is not None or self.status is not None or self.source is not None:
            raise ValueError('ROLLOUT_MISSING_STATE_INVALID')
        return self


MismatchReason = Literal['PRIMARY_RESULT_MISSING', 'SHADOW_RESULT_MISSING',
    'STOCK_MISMATCH', 'AVAILABLE_MISMATCH', 'STATUS_MISMATCH', 'SOURCE_MISMATCH']


class InventoryShadowComparison(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    product_id: str = Field(min_length=1, max_length=64)
    primary: InventoryRolloutObservation
    shadow: InventoryRolloutObservation
    match: bool
    mismatch_reason: tuple[MismatchReason, ...]

    @staticmethod
    def reasons(primary, shadow):
        reasons = []
        if not primary.present: reasons.append('PRIMARY_RESULT_MISSING')
        if not shadow.present: reasons.append('SHADOW_RESULT_MISSING')
        for field in ('stock', 'available', 'status', 'source'):
            if getattr(primary, field) != getattr(shadow, field):
                reasons.append(field.upper() + '_MISMATCH')
        return tuple(reasons)

    @model_validator(mode='after')
    def comparison_matches_observations(self):
        reasons = self.reasons(self.primary, self.shadow)
        if self.mismatch_reason != reasons or self.match != (not reasons):
            raise ValueError('ROLLOUT_COMPARISON_INVALID')
        return self


class InventoryRolloutResult(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    primary: InventoryResult
    shadow: InventoryResult | None = None
    selected: bool
    shadow_executed: bool = False
    shadow_latency_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    control_revision: int = Field(ge=0)
    outcome: Literal['DISABLED', 'NOT_SAMPLED', 'COMPLETED', 'PRIMARY_FAILED',
                     'SHADOW_FAILED', 'SHADOW_TIMEOUT', 'SHADOW_ERROR',
                     'ROLLED_BACK', 'CONFIG_CHANGED']
    comparisons: tuple[InventoryShadowComparison, ...] = Field(default=(), max_length=100)
    error_code: str | None = None
    error_type: str | None = None

    @model_validator(mode='after')
    def only_completed_has_comparisons(self):
        if self.outcome == 'COMPLETED':
            if not self.selected or not self.shadow_executed or self.shadow is None or not self.shadow.success:
                raise ValueError('ROLLOUT_COMPLETION_INVALID')
        elif self.comparisons:
            raise ValueError('ROLLOUT_FAILED_COMPARISON_INVALID')
        return self
