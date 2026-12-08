"""Observation-only window metrics; never a rollout approval or safety proof."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class WorkflowShadowMetrics(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    total_requests: int = Field(ge=0)
    matched_requests: int = Field(ge=0)
    legacy_failed: int = Field(ge=0)
    workflow_failed: int = Field(ge=0)
    shadow_failed: int = Field(ge=0)
    inconclusive_requests: int = Field(ge=0)
    mismatch_requests: int = Field(ge=0)
    both_failed: int = Field(ge=0)
    failed_requests: int = Field(ge=0)  # union, not sum of failed branches
    comparable_requests: int = Field(ge=0)
    match_rate: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    failure_rate: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    comparison_coverage: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    comparable_match_rate: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    product_match_rate: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    inventory_match_rate: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    strategy_match_rate: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    product_comparisons: int = Field(ge=0)
    inventory_comparisons: int = Field(ge=0)
    strategy_comparisons: int = Field(ge=0)
    latency_p50: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    latency_p95: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    latency_p99: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    latency_sample_count: int = Field(ge=0)
    latency_basis: Literal['new_shadow_port_wall_clock_ms'] = 'new_shadow_port_wall_clock_ms'
    status: Literal['INCONCLUSIVE','OBSERVATIONS_AVAILABLE']
    reason: Literal['NO_DATA','INSUFFICIENT_COMPARABLE_SAMPLES'] | None = None
    minimum_comparable_samples: int = Field(ge=1)
    window_capacity: int = Field(ge=1)
    shadow_failure_scope: Literal['inconsistent_result_evidence_only'] = 'inconsistent_result_evidence_only'
    observation_only: Literal[True] = True

    @model_validator(mode='after')
    def coherent_counts(self):
        n = self.total_requests
        if n > self.window_capacity or self.comparable_requests != self.matched_requests + self.mismatch_requests:
            raise ValueError('METRICS_INVALID_WINDOW_COUNTS')
        if self.matched_requests + self.mismatch_requests + self.inconclusive_requests + self.failed_requests != n:
            raise ValueError('METRICS_INVALID_PARTITION')
        if self.both_failed > min(self.legacy_failed,self.workflow_failed):
            raise ValueError('METRICS_INVALID_FAILURE_COUNTS')
        if any(value > self.failed_requests for value in (self.legacy_failed,self.workflow_failed,self.shadow_failed)):
            raise ValueError('METRICS_INVALID_FAILURE_UNION')
        if self.status == 'OBSERVATIONS_AVAILABLE' and self.comparable_requests < self.minimum_comparable_samples:
            raise ValueError('METRICS_INSUFFICIENT_EVIDENCE')
        return self
