"""Read-only guard with temporary SQLite and synthetic shadow observations."""
import asyncio
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError
from sqlalchemy import text

from models.inventory_rollout_config import RolloutSettings
from models.inventory_rollout_guard_schema import GuardLatencySample, GuardThresholds
from models.inventory_rollout_schemas import InventoryRolloutConfig
from services.inventory_rollout_guard import InventoryRolloutGuard
from services.inventory_rollout_service import InventoryRolloutService
from tests.test_inventory_rollout_control_plane import setup
from tests.test_inventory_rollout_service import Agent, PRODUCTS, result


POLICY = GuardThresholds(min_shadow_requests=2, min_comparisons=2,
    safe_mismatch_rate=.1, rollback_mismatch_rate=.5,
    safe_unknown_rate=.1, rollback_unknown_rate=.5,
    safe_timeout_rate=.1, rollback_timeout_rate=.5,
    safe_latency_p95_ms=100.0, rollback_latency_p95_ms=500.0)


async def observations(repo, metrics, kinds=('match', 'match'), durations=None):
    config = await repo.update(RolloutSettings(enabled=True, percentage=100, state='SHADOW'),
        expected_version=(await repo.get_config()).version, actor='synthetic')
    samples = []
    for i, kind in enumerate(kinds):
        shadow = result()
        if kind == 'mismatch': shadow = result(0, 'redis', 'out_of_stock')
        if kind == 'unknown': shadow = result(None, 'unknown', 'unknown')
        report = await InventoryRolloutService(Agent(result()), Agent(shadow),
            config=InventoryRolloutConfig(enabled=True, percentage=100)).run(PRODUCTS, sample_key='synthetic')
        if kind == 'timeout':
            report = report.model_copy(update={'outcome': 'SHADOW_TIMEOUT', 'shadow': None, 'comparisons': ()})
        if kind == 'failure':
            report = report.model_copy(update={'outcome': 'SHADOW_ERROR', 'shadow': None, 'comparisons': ()})
        report = report.model_copy(update={'control_revision': config.version})
        await metrics.record(report, version=config.version, observation_id=f'obs-{config.version}-{i}')
        samples.append(GuardLatencySample(version=config.version, observation_id=f'obs-{config.version}-{i}',
            latency_ms=durations[i] if durations is not None else 10.0))
    return config.version, tuple(samples)


@pytest.mark.parametrize('kinds,durations,decision', [
    (('match', 'match'), (10.0, 20.0), 'SAFE_TO_INCREASE'),
    (('match', 'mismatch'), (10.0, 20.0), 'ROLLBACK_REQUIRED'),
    (('match', 'unknown'), (10.0, 20.0), 'ROLLBACK_REQUIRED'),
    (('match', 'timeout'), (10.0, 20.0), 'ROLLBACK_REQUIRED'),
    (('timeout', 'timeout'), (10.0, 20.0), 'ROLLBACK_REQUIRED'),
    (('match', 'match'), (10.0, 500.0), 'ROLLBACK_REQUIRED'),
    (('match', 'match'), (10.0, 200.0), 'HOLD'),
    (('match', 'failure'), (10.0, 20.0), 'HOLD'),
])
def test_decisions_rates_latency_and_no_control_writes(tmp_path, kinds, durations, decision):
    async def run():
        db, repo, metrics = await setup(tmp_path)
        try:
            version, samples = await observations(repo, metrics, kinds, durations)
            before = await repo.history(); counts = await metrics.totals()
            verdict = await InventoryRolloutGuard(metrics, thresholds=POLICY).evaluate(version=version, latency_samples=samples)
            assert verdict.decision == decision
            assert verdict.counters.shadow_total == 2
            assert verdict.timeout_rate == kinds.count('timeout') / 2
            comparison_count = sum(k not in ('timeout', 'failure') for k in kinds)
            assert verdict.comparison_count == comparison_count
            assert verdict.mismatch_rate == (sum(k in ('mismatch', 'unknown') for k in kinds) / comparison_count if comparison_count else None)
            assert verdict.unknown_rate == (kinds.count('unknown') / comparison_count if comparison_count else None)
            assert verdict.latency.mean_ms == sum(durations) / 2
            assert verdict.latency.p95_ms == max(durations)
            assert await repo.history() == before and await metrics.totals() == counts
        finally: await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('sample_mode', ['missing', 'partial'])
def test_missing_latency_never_becomes_zero_or_safe(tmp_path, sample_mode):
    async def run():
        db, repo, metrics = await setup(tmp_path)
        try:
            version, samples = await observations(repo, metrics)
            verdict = await InventoryRolloutGuard(metrics, thresholds=POLICY).evaluate(version=version,
                latency_samples=() if sample_mode == 'missing' else samples[:1])
            assert verdict.decision == 'HOLD' and 'GUARD_LATENCY_INCOMPLETE' in verdict.reasons
            if sample_mode == 'missing': assert verdict.latency.p95_ms is None
        finally: await db.close()
    asyncio.run(run())


def test_insufficient_sample_default_off_and_stale_version(tmp_path):
    async def run():
        db, repo, metrics = await setup(tmp_path)
        try:
            guard = InventoryRolloutGuard(metrics, thresholds=POLICY)
            assert (await guard.evaluate(version=0)).decision == 'HOLD'
            version, samples = await observations(repo, metrics, ('mismatch',))
            verdict = await guard.evaluate(version=version, latency_samples=samples)
            assert verdict.decision == 'HOLD' and 'GUARD_INSUFFICIENT_SHADOW_REQUESTS' in verdict.reasons
            await repo.rollback(expected_version=version, actor='synthetic')
            stale = await guard.evaluate(version=version, latency_samples=samples)
            assert stale.decision == 'HOLD' and 'GUARD_VERSION_NOT_CURRENT' in stale.reasons
        finally: await db.close()
    asyncio.run(run())


def test_version_window_isolation_and_latency_binding(tmp_path):
    async def run():
        db, repo, metrics = await setup(tmp_path)
        try:
            old, _ = await observations(repo, metrics, ('mismatch', 'mismatch'))
            version, samples = await observations(repo, metrics)
            guard = InventoryRolloutGuard(metrics, thresholds=POLICY)
            assert (await guard.evaluate(version=version, latency_samples=samples)).decision == 'SAFE_TO_INCREASE'
            assert (await guard.evaluate(version=old)).decision == 'HOLD'
            # [start, end) boundary, including non-UTC timezone conversion.
            time = datetime(2026, 1, 1, tzinfo=timezone.utc)
            async with db.engine.begin() as connection:
                await connection.execute(text('UPDATE inventory_rollout_metrics SET created_at=:t WHERE version=:v'), {'t':time.isoformat(), 'v':version})
            excluded = await guard.evaluate(version=version, window_start=time-timedelta(seconds=1), window_end=time)
            assert excluded.counters.shadow_total == 0
            included = await guard.evaluate(version=version, window_start=time.astimezone(timezone(timedelta(hours=8))),
                window_end=time+timedelta(seconds=1), latency_samples=samples)
            assert included.decision == 'SAFE_TO_INCREASE'
            with pytest.raises(ValueError, match='NOT_IN_WINDOW'):
                await guard.evaluate(version=version, latency_samples=samples)
        finally: await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('bad', ['duplicate', 'wrong_version', 'unknown_observation'])
def test_latency_evidence_rejected(tmp_path, bad):
    async def run():
        db, repo, metrics = await setup(tmp_path)
        try:
            version, samples = await observations(repo, metrics)
            supplied = (samples[0], samples[0]) if bad == 'duplicate' else (
                samples[0].model_copy(update={'version': 999}) if bad == 'wrong_version' else
                samples[0].model_copy(update={'observation_id': 'not-recorded'}),)
            with pytest.raises(ValueError):
                await InventoryRolloutGuard(metrics, thresholds=POLICY).evaluate(version=version, latency_samples=supplied)
        finally: await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('payload', [dict(latency_ms=-1.0), dict(latency_ms=float('nan')),
    dict(latency_ms=float('inf')), dict(latency_ms='10'), dict(version=True)])
def test_latency_schema_strict_and_finite(payload):
    values = dict(version=1, observation_id='synthetic', latency_ms=10.0)
    values.update(payload)
    with pytest.raises(ValidationError): GuardLatencySample(**values)


@pytest.mark.parametrize('payload', [dict(min_shadow_requests=0), dict(safe_timeout_rate=.9),
    dict(rollback_latency_p95_ms=100.0), dict(safe_unknown_rate=float('nan'))])
def test_thresholds_invalid(payload):
    with pytest.raises(ValidationError): GuardThresholds(**payload)


def test_corrupt_metrics_hold_and_database_unavailable(tmp_path):
    async def run():
        db, repo, metrics = await setup(tmp_path)
        try:
            version, _ = await observations(repo, metrics)
            async with db.engine.begin() as connection:
                await connection.execute(text('UPDATE inventory_rollout_metrics SET unknown=999 WHERE version=:v'), {'v':version})
            verdict = await InventoryRolloutGuard(metrics).evaluate(version=version)
            assert verdict.decision == 'HOLD' and verdict.reasons == ('GUARD_METRICS_INVALID',)
            async with db.engine.begin() as connection:
                await connection.execute(text('DROP TABLE inventory_rollout_metrics'))
            verdict = await InventoryRolloutGuard(metrics).evaluate(version=version)
            assert verdict.decision == 'HOLD' and verdict.reasons == ('GUARD_METRICS_UNAVAILABLE',)
        finally: await db.close()
    asyncio.run(run())


def test_guard_on_real_agent_fake_redis_observation(tmp_path):
    from agents.inventory_agent import InventoryAgent
    from services.inventory_query_service import InventoryPolicyQueryService
    from services.inventory_read_policy import InventoryReadPolicyService
    from services.redis_inventory_v2 import RedisInventoryV2Service
    from tests.test_inventory_outbox_repository import setup as inventory_setup
    from tests.test_inventory_redis_v2_protocol import FakeRedis
    async def run():
        db, repo, metrics = await setup(tmp_path)
        inventory = await inventory_setup(tmp_path)
        try:
            fake = FakeRedis()
            agent = InventoryAgent(inventory_query_service=InventoryPolicyQueryService(
                InventoryReadPolicyService(inventory, RedisInventoryV2Service(fake))))
            await repo.update(RolloutSettings(enabled=True, percentage=100, state='SHADOW'), expected_version=0, actor='synthetic')
            report = await InventoryRolloutService(agent, agent,
                config=InventoryRolloutConfig(enabled=True, percentage=100)).run(PRODUCTS, sample_key='synthetic')
            report = report.model_copy(update={'control_revision':1})
            await metrics.record(report, version=1, observation_id='fake-redis-agent')
            verdict = await InventoryRolloutGuard(metrics, thresholds=GuardThresholds(min_shadow_requests=1, min_comparisons=1)).evaluate(
                version=1, latency_samples=(GuardLatencySample(version=1, observation_id='fake-redis-agent', latency_ms=10.0),))
            assert verdict.decision == 'SAFE_TO_INCREASE' and verdict.mismatch_rate == 0
            assert (await inventory.get_inventory('P001')).stock == 10
        finally:
            await inventory.close(); await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('kind', ['naive', 'reverse', 'program_error'])
def test_invalid_window_and_program_errors_not_hidden(tmp_path, kind, monkeypatch):
    async def run():
        db, _, metrics = await setup(tmp_path)
        try:
            guard = InventoryRolloutGuard(metrics)
            if kind == 'program_error':
                def broken(): raise RuntimeError('synthetic-program-error')
                monkeypatch.setattr(metrics.repository.database, 'session_factory', broken)
                with pytest.raises(RuntimeError, match='synthetic-program-error'):
                    await guard.evaluate(version=0)
            else:
                end = datetime.now(timezone.utc)
                start = datetime.now() if kind == 'naive' else end + timedelta(seconds=1)
                with pytest.raises(ValueError):
                    await guard.evaluate(version=0, window_start=start, window_end=end)
        finally: await db.close()
    asyncio.run(run())
