"""Read-only development safety assessment contracts; no rollout authorization."""
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from models.inventory_rollout_config import RolloutCounters


class GuardThresholds(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True, allow_inf_nan=False)
    min_shadow_requests: int = Field(default=100, ge=1)
    min_comparisons: int = Field(default=100, ge=1)
    safe_mismatch_rate: float = Field(default=0.01, ge=0, le=1)
    rollback_mismatch_rate: float = Field(default=0.05, ge=0, le=1)
    safe_unknown_rate: float = Field(default=0.01, ge=0, le=1)
    rollback_unknown_rate: float = Field(default=0.05, ge=0, le=1)
    safe_timeout_rate: float = Field(default=0.01, ge=0, le=1)
    rollback_timeout_rate: float = Field(default=0.05, ge=0, le=1)
    safe_latency_p95_ms: float = Field(default=200.0, gt=0)
    rollback_latency_p95_ms: float = Field(default=1000.0, gt=0)

    @model_validator(mode='after')
    def ordered_thresholds(self):
        for metric in ('mismatch_rate', 'unknown_rate', 'timeout_rate', 'latency_p95_ms'):
            if getattr(self, 'safe_' + metric) >= getattr(self, 'rollback_' + metric):
                raise ValueError('GUARD_THRESHOLDS_NOT_ORDERED')
        return self


class GuardLatencySample(BaseModel):
    """Actual shadow execution elapsed time, including timeout; never total API time."""
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True, allow_inf_nan=False)
    observation_id: str = Field(min_length=1, max_length=64, pattern=r'^[A-Za-z0-9_.-]+$')
    version: int = Field(ge=0)
    latency_ms: float = Field(ge=0)


class GuardLatencySummary(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True, allow_inf_nan=False)
    count: int = Field(default=0, ge=0)
    mean_ms: float | None = Field(default=None, ge=0)
    p95_ms: float | None = Field(default=None, ge=0)
    max_ms: float | None = Field(default=None, ge=0)


class InventoryRolloutGuardResult(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True, allow_inf_nan=False)
    decision: Literal['SAFE_TO_INCREASE', 'HOLD', 'ROLLBACK_REQUIRED']
    version: int = Field(ge=0)
    current_version: int | None = Field(default=None, ge=0)
    window_start: datetime
    window_end: datetime
    counters: RolloutCounters = Field(default_factory=RolloutCounters)
    comparison_count: int = Field(default=0, ge=0)
    mismatch_rate: float | None = Field(default=None, ge=0, le=1)
    unknown_rate: float | None = Field(default=None, ge=0, le=1)
    timeout_rate: float | None = Field(default=None, ge=0, le=1)
    latency: GuardLatencySummary = Field(default_factory=GuardLatencySummary)
    thresholds: GuardThresholds
    reasons: tuple[str, ...]
