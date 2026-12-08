"""Automatic evidence only; temporary SQLite, synthetic Agents/Fake Redis."""
import asyncio

import pytest
from pydantic import ValidationError
from sqlalchemy import func, select, text
from sqlalchemy.exc import OperationalError

from models.inventory_rollout_config import InventoryRolloutMetricModel, RolloutSettings
from models.inventory_rollout_guard_schema import GuardThresholds
from models.inventory_shadow_observation import InventoryShadowObservation, InventoryShadowObservationModel
from services.inventory_rollout_control_plane import InventoryRolloutControlPlane
from services.inventory_rollout_guard import InventoryRolloutGuard
from services.inventory_shadow_recorder import InventoryShadowRecorder, ShadowObservationConflict
from tests.test_inventory_rollout_control_plane import setup, plane
from tests.test_inventory_rollout_service import Agent, PRODUCTS, result


async def enable(repo, timeout=5000):
    return await repo.update(RolloutSettings(enabled=True, state='SHADOW', percentage=100,
        shadow_timeout_ms=timeout), expected_version=(await repo.get_config()).version, actor='synthetic')


def guard(metrics):
    return InventoryRolloutGuard(metrics, thresholds=GuardThresholds(min_shadow_requests=1, min_comparisons=1))


@pytest.mark.parametrize('kind,outcome', [('success','SUCCESS'), ('failed','FAILED'), ('error','FAILED'), ('timeout','TIMEOUT')])
def test_automatic_lifecycle_terminal_metrics_and_guard(tmp_path, kind, outcome):
    async def run():
        db, repo, metrics = await setup(tmp_path)
        class Shadow:
            async def run(self, **kwargs):
                if kind == 'error': raise RuntimeError('secret-sentinel-not-persisted')
                if kind == 'timeout': await asyncio.Event().wait()
                return result().model_copy(update={'success':kind != 'failed'})
        try:
            await enable(repo, timeout=1 if kind == 'timeout' else 5000)
            original = result()
            output = await plane(repo, metrics, Agent(original), Shadow()).run(PRODUCTS, sample_key='synthetic')
            assert output.report.primary is original and output.observation_saved and output.metrics_saved
            observed = await InventoryShadowRecorder(metrics).get(output.observation_id)
            assert observed.outcome == outcome and observed.version == output.config_version
            assert observed.latency_ms == output.report.shadow_latency_ms and observed.latency_ms >= 0
            assert observed.finished_at is not None and 'secret-sentinel' not in observed.model_dump_json()
            verdict = await guard(metrics).evaluate(version=output.config_version)
            assert verdict.latency.count == 1 and verdict.latency.p95_ms == observed.latency_ms
            if kind == 'success': assert verdict.decision == 'SAFE_TO_INCREASE'
            elif kind == 'timeout': assert verdict.decision == 'ROLLBACK_REQUIRED'
            else: assert verdict.decision == 'HOLD'
            assert (await repo.get_config()).percentage == 100
        finally: await db.close()
    asyncio.run(run())


def test_start_durable_before_execution_then_success_and_no_manual_samples(tmp_path):
    async def run():
        db, repo, metrics = await setup(tmp_path)
        entered, release = asyncio.Event(), asyncio.Event()
        class Shadow:
            async def run(self, **kwargs):
                entered.set(); await release.wait(); return result()
        try:
            await enable(repo)
            task = asyncio.create_task(plane(repo, metrics, shadow=Shadow()).run(PRODUCTS, sample_key='synthetic'))
            await entered.wait()
            async with db.session_factory() as session:
                row = (await session.execute(select(InventoryShadowObservationModel))).scalar_one()
                assert row.outcome == 'START' and row.latency_ms is None
                assert (await session.execute(select(func.count()).select_from(InventoryRolloutMetricModel))).scalar_one() == 0
            verdict = await guard(metrics).evaluate(version=1)
            assert verdict.decision == 'HOLD' and 'GUARD_SHADOW_INCOMPLETE' in verdict.reasons
            release.set(); await task
            verdict = await guard(metrics).evaluate(version=1)
            assert verdict.latency.count == 1 and verdict.decision == 'SAFE_TO_INCREASE'
        finally: await db.close()
    asyncio.run(run())


def test_monotonic_latency_excludes_primary_and_start_persistence(tmp_path, monkeypatch):
    import services.inventory_rollout_service as rollout_module
    async def run():
        db, repo, metrics = await setup(tmp_path)
        clock = [0.0]
        monkeypatch.setattr(rollout_module, 'perf_counter', lambda: clock[0])
        class Primary:
            async def run(self, **kwargs): clock[0] += 100; return result()
        class Shadow:
            async def run(self, **kwargs): clock[0] += .025; return result()
        class Recorder(InventoryShadowRecorder):
            async def start(self, **kwargs):
                clock[0] += 50
                return await super().start(**kwargs)
        try:
            await enable(repo)
            output = await InventoryRolloutControlPlane(repo, metrics, Primary(), Shadow(), recorder=Recorder(metrics)).run(PRODUCTS, sample_key='synthetic')
            assert output.report.shadow_latency_ms == pytest.approx(25.0)
            assert (await guard(metrics).evaluate(version=1)).latency.mean_ms == pytest.approx(25.0)
        finally: await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('mode', ['off', 'not_sampled', 'primary_failed'])
def test_no_start_for_unexecuted_shadow(tmp_path, mode):
    async def run():
        db, repo, metrics = await setup(tmp_path)
        try:
            if mode != 'off': await enable(repo)
            controller = InventoryRolloutControlPlane(repo, metrics,
                Agent(result().model_copy(update={'success':mode != 'primary_failed'})), Agent(result()),
                bucket_provider=lambda _: 9999)
            if mode == 'not_sampled':
                await repo.update(RolloutSettings(enabled=True, state='SHADOW', percentage=1), expected_version=1, actor='synthetic')
            output = await controller.run(PRODUCTS, sample_key='synthetic')
            assert output.observation_id is None and not output.observation_saved
            assert output.report.shadow_latency_ms is None
            async with db.session_factory() as session:
                assert (await session.execute(select(func.count()).select_from(InventoryShadowObservationModel))).scalar_one() == 0
        finally: await db.close()
    asyncio.run(run())


def test_terminal_and_metrics_idempotent_and_atomic_failure(tmp_path):
    async def run():
        db, repo, metrics = await setup(tmp_path)
        try:
            await enable(repo)
            recorder = InventoryShadowRecorder(metrics)
            output = await plane(repo, metrics).run(PRODUCTS, sample_key='synthetic')
            assert not await recorder.finish(output.report, observation_id=output.observation_id, version=1)
            assert (await metrics.totals()).shadow_total == 1
            with pytest.raises(ShadowObservationConflict):
                await recorder.finish(output.report.model_copy(update={'shadow_latency_ms':999.0}), observation_id=output.observation_id, version=1)
            await recorder.start(observation_id='atomic', version=1)
            async with db.engine.begin() as conn:
                await conn.execute(text('DROP TABLE inventory_rollout_metrics'))
            with pytest.raises(OperationalError):
                await recorder.finish(output.report, observation_id='atomic', version=1)
            assert (await recorder.get('atomic')).outcome == 'START'
        finally: await db.close()
    asyncio.run(run())


def test_recording_failure_retains_primary_and_guard_holds(tmp_path):
    async def run():
        db, repo, metrics = await setup(tmp_path)
        try:
            await enable(repo)
            async with db.engine.begin() as conn:
                await conn.execute(text('DROP TABLE inventory_shadow_observation'))
            original = result()
            output = await plane(repo, metrics, primary=Agent(original)).run(PRODUCTS, sample_key='synthetic')
            assert output.report.primary is original and output.metrics_saved and not output.observation_saved
            assert 'ROLLOUT_OBSERVATION_START_NOT_SAVED' in output.error_codes
            verdict = await guard(metrics).evaluate(version=1)
            assert verdict.decision == 'HOLD' and 'GUARD_OBSERVATION_UNAVAILABLE' in verdict.reasons
        finally: await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('mode', ['missing','wrong_outcome','invalid_latency'])
def test_guard_rejects_missing_or_corrupt_terminal_evidence(tmp_path, mode):
    async def run():
        db, repo, metrics = await setup(tmp_path)
        try:
            await enable(repo)
            output = await plane(repo, metrics).run(PRODUCTS, sample_key='synthetic')
            async with db.engine.begin() as conn:
                if mode == 'missing':
                    await conn.execute(text('DELETE FROM inventory_shadow_observation'))
                elif mode == 'wrong_outcome':
                    await conn.execute(text("UPDATE inventory_shadow_observation SET outcome='FAILED'"))
                else:
                    await conn.execute(text('UPDATE inventory_shadow_observation SET latency_ms=:value'), {'value':float('inf')})
            verdict = await guard(metrics).evaluate(version=1)
            assert verdict.decision == 'HOLD'
            assert any(r.startswith('GUARD_OBSERVATION_') for r in verdict.reasons)
        finally: await db.close()
    asyncio.run(run())


def test_cancellation_keeps_unfinished_start_and_recreated_recorder_reads(tmp_path):
    async def run():
        db, repo, metrics = await setup(tmp_path)
        entered = asyncio.Event()
        class Shadow:
            async def run(self, **kwargs): entered.set(); await asyncio.Event().wait()
        try:
            await enable(repo)
            task = asyncio.create_task(plane(repo, metrics, shadow=Shadow()).run(PRODUCTS, sample_key='synthetic'))
            await entered.wait(); task.cancel()
            with pytest.raises(asyncio.CancelledError): await task
            async with db.session_factory() as session:
                row = (await session.execute(select(InventoryShadowObservationModel))).scalar_one()
                key = row.observation_id
            assert (await InventoryShadowRecorder(metrics).get(key)).outcome == 'START'
            verdict = await guard(metrics).evaluate(version=1)
            assert verdict.decision == 'HOLD' and 'GUARD_SHADOW_INCOMPLETE' in verdict.reasons
        finally: await db.close()
    asyncio.run(run())


def test_fake_redis_agent_records_automatic_evidence(tmp_path):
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
            agent = InventoryAgent(inventory_query_service=InventoryPolicyQueryService(
                InventoryReadPolicyService(inventory, RedisInventoryV2Service(FakeRedis()))))
            await enable(repo)
            output = await plane(repo, metrics, agent, agent).run(PRODUCTS, sample_key='synthetic')
            assert output.observation_saved
            verdict = await guard(metrics).evaluate(version=1)
            assert verdict.latency.count == 1 and verdict.counters.match == 1
            assert (await inventory.get_inventory('P001')).stock == 10
        finally: await inventory.close(); await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('fields', [dict(outcome='SUCCESS'), dict(outcome='START',latency_ms=1.0),
    dict(outcome='SUCCESS',latency_ms=-1.0,finished_at='time'), dict(outcome='BOGUS')])
def test_lifecycle_schema_invalid(fields):
    values = dict(observation_id='synthetic',version=1,outcome='START',started_at='time')
    values.update(fields)
    with pytest.raises(ValidationError): InventoryShadowObservation(**values)


def test_recreated_database_and_recorder_read_persisted_evidence(tmp_path):
    from services.database import DatabaseService
    from services.inventory_rollout_repository import InventoryRolloutRepository
    from services.inventory_rollout_metrics import InventoryRolloutMetrics
    async def run():
        db, repo, metrics = await setup(tmp_path)
        other = DatabaseService('sqlite+aiosqlite:///' + str(tmp_path / 'control.db'))
        try:
            await enable(repo)
            output = await plane(repo, metrics).run(PRODUCTS, sample_key='synthetic')
            second_metrics = InventoryRolloutMetrics(InventoryRolloutRepository(other))
            observed = await InventoryShadowRecorder(second_metrics).get(output.observation_id)
            assert observed.outcome == 'SUCCESS' and observed.latency_ms == output.report.shadow_latency_ms
            verdict = await guard(second_metrics).evaluate(version=1)
            assert verdict.latency.count == 1
        finally: await other.close(); await db.close()
    asyncio.run(run())


def test_concurrent_execution_has_unique_atomic_observations(tmp_path):
    async def run():
        db, repo, metrics = await setup(tmp_path)
        try:
            await enable(repo)
            controller = plane(repo, metrics)
            results = await asyncio.gather(*(controller.run(PRODUCTS, sample_key=f'synthetic-{i}') for i in range(5)))
            assert len({r.observation_id for r in results}) == 5
            assert all(r.observation_saved for r in results)
            assert (await metrics.totals()).shadow_total == 5
            assert (await guard(metrics).evaluate(version=1)).latency.count == 5
        finally: await db.close()
    asyncio.run(run())


def test_terminal_recording_failure_is_visible_and_does_not_mark_success(tmp_path):
    async def run():
        db, repo, metrics = await setup(tmp_path)
        try:
            await enable(repo)
            async with db.engine.begin() as conn:
                await conn.execute(text("CREATE TRIGGER reject_terminal BEFORE UPDATE ON inventory_shadow_observation BEGIN SELECT RAISE(ABORT,'synthetic'); END"))
            original = result()
            output = await plane(repo, metrics, primary=Agent(original)).run(PRODUCTS, sample_key='synthetic')
            assert output.report.primary is original and not output.metrics_saved and not output.observation_saved
            assert output.error_codes == ('ROLLOUT_METRICS_NOT_SAVED',)
            assert (await InventoryShadowRecorder(metrics).get(output.observation_id)).outcome == 'START'
            assert (await guard(metrics).evaluate(version=1)).decision == 'HOLD'
        finally: await db.close()
    asyncio.run(run())
