"""Read-only SQLite assessment. Never writes config, rolls back or calls agents.

Default timing evidence comes from Stage 4.10 persisted lifecycle observations.
Explicit samples remain a legacy isolated diagnostic option, not automatic data.
"""
from datetime import datetime, timedelta, timezone
from math import ceil

from pydantic import TypeAdapter, ValidationError
from sqlalchemy import case, func, select, text
from sqlalchemy.exc import SQLAlchemyError

from models.inventory_rollout_config import InventoryRolloutConfigModel, InventoryRolloutMetricModel, RolloutCounters
from models.inventory_rollout_guard_schema import (
    GuardLatencySample, GuardLatencySummary, GuardThresholds, InventoryRolloutGuardResult,
)
from services.inventory_rollout_repository import snapshot, validate_version
from models.inventory_shadow_observation import InventoryShadowObservation, InventoryShadowObservationModel


class InventoryRolloutGuard:
    def __init__(self, metrics, *, thresholds: GuardThresholds | None = None):
        self.metrics = metrics
        self.thresholds = thresholds if thresholds is not None else GuardThresholds()
        if not isinstance(self.thresholds, GuardThresholds):
            raise TypeError('GUARD_THRESHOLDS_REQUIRED')

    async def evaluate(self, *, version: int, window_start: datetime | None = None,
                       window_end: datetime | None = None,
                       latency_samples: tuple[GuardLatencySample, ...] | None = None) -> InventoryRolloutGuardResult:
        version = validate_version(version)
        end = window_end if window_end is not None else datetime.now(timezone.utc)
        start = window_start if window_start is not None else end - timedelta(minutes=15)
        for value in (start, end):
            if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
                raise ValueError('GUARD_AWARE_WINDOW_REQUIRED')
        start, end = start.astimezone(timezone.utc), end.astimezone(timezone.utc)
        if start >= end:
            raise ValueError('GUARD_WINDOW_INVALID')
        automatic = latency_samples is None
        samples = TypeAdapter(tuple[GuardLatencySample, ...]).validate_python(latency_samples if latency_samples is not None else (), strict=True)
        if len(samples) > 10_000:
            raise ValueError('GUARD_TOO_MANY_LATENCY_SAMPLES')
        if any(s.version != version for s in samples):
            raise ValueError('GUARD_LATENCY_VERSION_MISMATCH')
        if len({s.observation_id for s in samples}) != len(samples):
            raise ValueError('GUARD_DUPLICATE_LATENCY_SAMPLE')
        params = dict(version=version, window_start=start, window_end=end, thresholds=self.thresholds)
        model = InventoryRolloutMetricModel
        conditions = (model.version == version, model.created_at >= start.isoformat(), model.created_at < end.isoformat())
        names = tuple(RolloutCounters.model_fields)
        # Detect inconsistent rows before summing: unsigned SQL counts are not
        # sufficient evidence for safe decisions when written outside the SDK.
        outcomes = ('DISABLED', 'NOT_SAMPLED', 'COMPLETED', 'PRIMARY_FAILED',
            'SHADOW_FAILED', 'SHADOW_TIMEOUT', 'SHADOW_ERROR', 'ROLLED_BACK', 'CONFIG_CHANGED')
        bad = ((~model.outcome.in_(outcomes)) |
            (model.unknown > model.match + model.mismatch) |
            (model.timeout > model.shadow_total) | (model.shadow_total > 1) |
            ((model.match + model.mismatch > 0) & (model.outcome != 'COMPLETED')) |
            ((model.outcome == 'COMPLETED') & (model.shadow_total != 1)) |
            ((model.outcome == 'SHADOW_TIMEOUT') & (model.timeout != 1)))
        failures = model.outcome.in_(['SHADOW_ERROR', 'SHADOW_FAILED', 'PRIMARY_FAILED', 'CONFIG_CHANGED', 'ROLLED_BACK'])
        evidence_reasons = []
        reading_observations = False
        try:
            async with self.metrics.repository.database.session_factory() as session:
                # One read transaction keeps head, counters and sample bindings
                # on a consistent SQLite snapshot during concurrent updates.
                await session.execute(text('BEGIN'))
                head = (await session.execute(select(InventoryRolloutConfigModel)
                    .order_by(InventoryRolloutConfigModel.version.desc()).limit(1))).scalar_one_or_none()
                config = snapshot(head) if head else None
                row = (await session.execute(select(
                    *(func.coalesce(func.sum(getattr(model, name)), 0) for name in names),
                    func.coalesce(func.sum(case((bad, 1), else_=0)), 0),
                    func.coalesce(func.sum(case((failures, 1), else_=0)), 0)
                ).where(*conditions))).one()
                if automatic:
                    reading_observations = True
                    evidence = InventoryShadowObservationModel
                    pending = (await session.execute(select(func.count()).select_from(evidence).where(
                        evidence.version == version, evidence.outcome == 'START', evidence.started_at < end.isoformat()))).scalar_one()
                    if pending:
                        evidence_reasons.append('GUARD_SHADOW_INCOMPLETE')
                    # Terminal evidence must match the exact metric receipt, not
                    # merely have the same number of unrelated samples.
                    records = (await session.execute(select(model.observation_id, model.outcome,
                        *(getattr(evidence, name) for name in InventoryShadowObservation.model_fields))
                        .outerjoin(evidence, (evidence.observation_id == model.observation_id) & (evidence.version == model.version))
                        .where(*conditions, model.shadow_total == 1).limit(10_001))).all()
                    automatic_samples = []
                    if len(records) > 10_000:
                        evidence_reasons.append('GUARD_OBSERVATION_LIMIT_EXCEEDED')
                    else:
                        for record in records:
                            if record[2] is None:
                                evidence_reasons.append('GUARD_OBSERVATION_MISSING')
                                continue
                            try:
                                observation = InventoryShadowObservation(**dict(zip(InventoryShadowObservation.model_fields, record[2:])))
                            except ValidationError:
                                evidence_reasons.append('GUARD_OBSERVATION_INVALID')
                                continue
                            expected = 'TIMEOUT' if record[1] == 'SHADOW_TIMEOUT' else 'SUCCESS' if record[1] == 'COMPLETED' else 'FAILED'
                            if observation.outcome != expected:
                                evidence_reasons.append('GUARD_OBSERVATION_OUTCOME_MISMATCH')
                                continue
                            automatic_samples.append(GuardLatencySample(observation_id=record[0], version=version,
                                latency_ms=observation.latency_ms))
                    samples = tuple(automatic_samples)
                    reading_observations = False
                bound = set()
                # Bounded chunks avoid SQLite variable limits; never load all
                # observations or any user/stock payload into Python.
                ids = [s.observation_id for s in samples]
                for offset in range(0, len(ids), 400):
                    bound.update((await session.execute(select(model.observation_id)
                        .where(*conditions, model.shadow_total == 1,
                            model.observation_id.in_(ids[offset:offset + 400])))).scalars())
        except SQLAlchemyError:
            code = 'GUARD_OBSERVATION_UNAVAILABLE' if reading_observations else 'GUARD_METRICS_UNAVAILABLE'
            return InventoryRolloutGuardResult(**params, decision='HOLD', reasons=(code,))
        current_version = config.version if config else None
        counters = RolloutCounters(**dict(zip(names, row[:len(names)])))
        if row[-2]:
            return InventoryRolloutGuardResult(**params, current_version=current_version,
                decision='HOLD', reasons=('GUARD_METRICS_INVALID',))
        comparisons = counters.match + counters.mismatch
        mismatch = counters.mismatch / comparisons if comparisons else None
        unknown = counters.unknown / comparisons if comparisons else None
        timeout = counters.timeout / counters.shadow_total if counters.shadow_total else None
        if bound != set(ids):
            raise ValueError('GUARD_LATENCY_OBSERVATION_NOT_IN_WINDOW')
        durations = sorted(s.latency_ms for s in samples)
        latency = GuardLatencySummary(count=len(durations), mean_ms=sum(durations) / len(durations),
            p95_ms=durations[ceil(len(durations) * .95) - 1], max_ms=durations[-1]) if durations else GuardLatencySummary()
        reasons = list(dict.fromkeys(evidence_reasons))
        if config is None: reasons.append('GUARD_CONFIG_MISSING')
        elif config.version != version: reasons.append('GUARD_VERSION_NOT_CURRENT')
        elif config.state != 'SHADOW' or not config.enabled or config.percentage == 0:
            reasons.append('GUARD_SHADOW_NOT_ACTIVE')
        policy = self.thresholds
        enough = counters.shadow_total >= policy.min_shadow_requests
        if not enough: reasons.append('GUARD_INSUFFICIENT_SHADOW_REQUESTS')
        if comparisons < policy.min_comparisons: reasons.append('GUARD_INSUFFICIENT_COMPARISONS')
        if len(durations) != counters.shadow_total: reasons.append('GUARD_LATENCY_INCOMPLETE')
        if row[-1]: reasons.append('GUARD_FAILED_OBSERVATIONS')
        rates = dict(mismatch_rate=mismatch, unknown_rate=unknown, timeout_rate=timeout,
                     latency_p95_ms=latency.p95_ms)
        breached = []
        # An adequate request sample with severe evidence can recommend rollback
        # even if other evidence is incomplete (e.g. all requests timed out).
        if not evidence_reasons and enough and current_version == version and config and config.state == 'SHADOW' and config.enabled and config.percentage > 0:
            for metric, value in rates.items():
                if value is not None and value >= getattr(policy, 'rollback_' + metric):
                    if metric in ('mismatch_rate', 'unknown_rate') and comparisons < policy.min_comparisons:
                        continue
                    if metric == 'latency_p95_ms' and len(durations) != counters.shadow_total:
                        continue
                    breached.append('GUARD_ROLLBACK_' + metric.upper())
        if breached:
            decision = 'ROLLBACK_REQUIRED'
            reasons.extend(breached)
        else:
            for metric, value in rates.items():
                if value is not None and value > getattr(policy, 'safe_' + metric):
                    reasons.append('GUARD_HOLD_' + metric.upper())
            decision = 'HOLD' if reasons else 'SAFE_TO_INCREASE'
        return InventoryRolloutGuardResult(**params, current_version=current_version,
            decision=decision, counters=counters, comparison_count=comparisons,
            mismatch_rate=mismatch, unknown_rate=unknown, timeout_rate=timeout,
            latency=latency, reasons=tuple(reasons) if reasons else ('GUARD_THRESHOLDS_SATISFIED',))
