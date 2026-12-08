"""Thread-safe, bounded in-memory statistics over existing Shadow evidence only.

No execution, storage clients, logging of payloads, configuration changes or
rollout decisions. Percentiles use linear interpolation of successful NEW port
latencies. Replay/port wall time is not production LLM or E2E latency.
"""
from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from json import dumps
from math import floor, ceil
from threading import RLock

from pydantic import ValidationError

from models.workflow_shadow_metrics import WorkflowShadowMetrics
from models.workflow_shadow_result import WorkflowShadowResult
from services.workflow_shadow_runner import ResultComparator


class ShadowMetricsInputError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


@dataclass(frozen=True)
class _Observation:
    fingerprint: str
    category: str
    legacy_failed: bool
    workflow_failed: bool
    shadow_failed: bool
    product_match: bool | None
    inventory_match: bool | None
    strategy_match: bool | None
    latency_ms: float | None


def _rate(numerator, denominator):
    return numerator / denominator if denominator else None


def _percentile(values, quantile):
    if not values:
        return None
    index = (len(values)-1)*quantile
    lower,upper = floor(index),ceil(index)
    return values[lower] + (values[upper]-values[lower])*(index-lower)


class WorkflowShadowMetricsService:
    def __init__(self, *, min_samples: int = 30, max_samples: int = 10000):
        if (type(min_samples) is not int or type(max_samples) is not int
                or not 1 <= min_samples <= max_samples <= 100000):
            raise ShadowMetricsInputError('METRICS_INVALID_WINDOW_POLICY')
        self.min_samples,self.max_samples = min_samples,max_samples
        self._records = OrderedDict()
        self._lock = RLock()

    def record(self, result: WorkflowShadowResult) -> bool:
        """True=new observation, False=identical retry within retained window.

        Conflicting same-ID evidence and malformed payloads are explicitly
        rejected before mutation. No traceback/payload is logged here.
        """
        if not isinstance(result,WorkflowShadowResult):
            raise ShadowMetricsInputError('METRICS_TYPED_RESULT_REQUIRED')
        try:
            result = WorkflowShadowResult.model_validate(result.model_dump(warnings=False))
        except ValidationError as exc:
            raise ShadowMetricsInputError('METRICS_INVALID_RESULT') from exc
        # Pure comparison of existing facts, NEVER WorkflowShadowRunner.compare.
        expected = ResultComparator.compare(result.old_result,result.new_result)
        inconsistent = expected.model_dump() != result.comparison.model_dump()
        legacy_failed = result.old_result.status == 'OLD_FAILED'
        workflow_failed = result.new_result.status == 'NEW_FAILED'
        category = 'SHADOW_FAILED' if inconsistent else expected.outcome
        # Retain only counters/flags/latency/fingerprint, not product facts or
        # raw exception details, full results, histories, query, or user identity.
        fingerprint = sha256(dumps(result.model_dump(mode='json'),sort_keys=True,
            separators=(',',':'),ensure_ascii=True).encode('utf-8')).hexdigest()
        known = not inconsistent and not legacy_failed and not workflow_failed
        observation = _Observation(fingerprint,category,legacy_failed,workflow_failed,inconsistent,
            expected.product_ids_match if known else None,
            expected.inventory_match if known else None,
            expected.strategy_match if known else None,
            result.latency.new_ms if not workflow_failed and not inconsistent else None)
        with self._lock:
            existing = self._records.get(result.request_id)
            if existing is not None:
                if existing.fingerprint != fingerprint:
                    raise ShadowMetricsInputError('METRICS_REQUEST_ID_CONFLICT')
                return False
            self._records[result.request_id] = observation
            if len(self._records) > self.max_samples:
                self._records.popitem(last=False)
        return True

    def aggregate(self) -> WorkflowShadowMetrics:
        # Atomic window snapshot; expensive sorting/computation outside lock.
        with self._lock:
            records = tuple(self._records.values())
        n = len(records)
        matched = sum(row.category == 'MATCH' for row in records)
        mismatch = sum(row.category == 'MISMATCH' for row in records)
        comparable = matched+mismatch
        failed = sum(row.legacy_failed or row.workflow_failed or row.shadow_failed for row in records)
        samples = sorted(row.latency_ms for row in records if row.latency_ms is not None)
        product = [row.product_match for row in records if row.product_match is not None]
        inventory = [row.inventory_match for row in records if row.inventory_match is not None]
        strategy = [row.strategy_match for row in records if row.strategy_match is not None]
        sufficient = comparable >= self.min_samples
        return WorkflowShadowMetrics(total_requests=n,matched_requests=matched,mismatch_requests=mismatch,
            legacy_failed=sum(row.legacy_failed for row in records),
            workflow_failed=sum(row.workflow_failed for row in records),
            both_failed=sum(row.legacy_failed and row.workflow_failed for row in records),
            shadow_failed=sum(row.shadow_failed for row in records),failed_requests=failed,
            inconclusive_requests=sum(row.category == 'INCONCLUSIVE' for row in records),
            comparable_requests=comparable,match_rate=_rate(matched,n),failure_rate=_rate(failed,n),
            comparison_coverage=_rate(comparable,n),comparable_match_rate=_rate(matched,comparable),
            product_match_rate=_rate(sum(product),len(product)),product_comparisons=len(product),
            inventory_match_rate=_rate(sum(inventory),len(inventory)),inventory_comparisons=len(inventory),
            strategy_match_rate=_rate(sum(strategy),len(strategy)),strategy_comparisons=len(strategy),
            latency_p50=_percentile(samples,0.50),latency_p95=_percentile(samples,0.95),
            latency_p99=_percentile(samples,0.99),latency_sample_count=len(samples),
            status='OBSERVATIONS_AVAILABLE' if sufficient else 'INCONCLUSIVE',
            reason=None if sufficient else 'NO_DATA' if not n else 'INSUFFICIENT_COMPARABLE_SAMPLES',
            minimum_comparable_samples=self.min_samples,window_capacity=self.max_samples)
