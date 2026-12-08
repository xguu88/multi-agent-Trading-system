"""Temporary SQLite only; synthetic agents never contact Redis/LLM/MCP."""
import asyncio

import pytest
from pydantic import ValidationError
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError

from models.database_models import Base
from models.inventory_rollout_config import RolloutControlBase, RolloutSettings
from services.database import DatabaseService
from services.inventory_rollout_control_plane import InventoryRolloutControlPlane
from services.inventory_rollout_metrics import InventoryRolloutMetrics, RolloutObservationConflict
from services.inventory_rollout_repository import InventoryRolloutRepository, RolloutVersionConflict
from tests.test_inventory_rollout_service import Agent, PRODUCTS, result


async def setup(tmp_path):
    db = DatabaseService('sqlite+aiosqlite:///' + str(tmp_path / 'control.db'))
    async with db.engine.begin() as connection:
        await connection.run_sync(RolloutControlBase.metadata.create_all)
    repo = InventoryRolloutRepository(db)
    await repo.initialize()
    return db, repo, InventoryRolloutMetrics(repo)


def plane(repo, metrics, primary=None, shadow=None):
    return InventoryRolloutControlPlane(repo, metrics, primary or Agent(result()),
        shadow or Agent(result()), bucket_provider=lambda _: 0)


def test_defaults_off_and_metadata_isolated(tmp_path):
    async def run():
        db, repo, metrics = await setup(tmp_path)
        try:
            config = await repo.get_config()
            assert (config.enabled, config.percentage, config.version, config.state) == (False, 0, 0, 'OFF')
            assert 'inventory_rollout_config' not in Base.metadata.tables
            assert 'inventory_rollout_metrics' not in Base.metadata.tables
            shadow = Agent(result(1))
            report = await plane(repo, metrics, shadow=shadow).run(PRODUCTS, sample_key='synthetic')
            assert report.report.outcome == 'DISABLED' and shadow.calls == 0
            assert report.metrics_saved and (await metrics.totals()).shadow_total == 0
            assert len(await repo.history()) == 1
        finally:
            await db.engine.dispose()
    asyncio.run(run())


@pytest.mark.parametrize('kwargs', [dict(enabled=True), dict(percentage=1),
    dict(state='SHADOW'), dict(state='CANARY'), dict(percentage=101),
    dict(percentage=-1), dict(enabled='true'), dict(state='INVALID')])
def test_invalid_state_rejected(kwargs):
    with pytest.raises(ValidationError):
        RolloutSettings(**kwargs)


def test_persistence_audit_cas_and_rollback_across_instances(tmp_path):
    async def run():
        db, repo, metrics = await setup(tmp_path)
        other = DatabaseService('sqlite+aiosqlite:///' + str(tmp_path / 'control.db'))
        replica = InventoryRolloutRepository(other)
        try:
            changed = await repo.update(RolloutSettings(enabled=True, percentage=100, state='SHADOW'),
                expected_version=0, actor='synthetic-admin')
            assert changed.version == 1 and (await replica.get_config()) == changed
            with pytest.raises(RolloutVersionConflict):
                await replica.rollback(expected_version=0, actor='synthetic-admin')
            assert len(await repo.history()) == 2
            seen = await plane(replica, InventoryRolloutMetrics(replica)).run(PRODUCTS, sample_key='x')
            assert seen.config_version == 1 and seen.report.outcome == 'COMPLETED'
            await replica.rollback(expected_version=1, actor='synthetic-admin')
            seen = await plane(repo, metrics).run(PRODUCTS, sample_key='x')
            assert seen.config_version == 2 and seen.report.outcome == 'DISABLED'
            assert [c.state for c in await repo.history()] == ['OFF', 'SHADOW', 'OFF']
        finally:
            await other.engine.dispose()
            await db.engine.dispose()
    asyncio.run(run())


def test_concurrent_config_update_has_one_winner(tmp_path):
    async def run():
        db, repo, _ = await setup(tmp_path)
        other = DatabaseService('sqlite+aiosqlite:///' + str(tmp_path / 'control.db'))
        try:
            replicas = [repo, InventoryRolloutRepository(other)]
            outcomes = await asyncio.gather(*(r.update(RolloutSettings(enabled=True,
                percentage=50, state='SHADOW'), expected_version=0, actor='synthetic')
                for r in replicas), return_exceptions=True)
            assert sum(isinstance(o, RolloutVersionConflict) for o in outcomes) == 1
            assert (await repo.get_config()).version == 1
            assert len(await repo.history()) == 2
        finally:
            await other.engine.dispose()
            await db.engine.dispose()
    asyncio.run(run())


@pytest.mark.parametrize('version', [-1, True, '0'])
def test_invalid_expected_version(tmp_path, version):
    async def run():
        db, repo, _ = await setup(tmp_path)
        try:
            with pytest.raises((ValueError, ValidationError)):
                await repo.rollback(expected_version=version, actor='synthetic')
            assert (await repo.get_config()).version == 0
        finally:
            await db.engine.dispose()
    asyncio.run(run())


def test_canary_intent_never_promotes_or_runs_shadow(tmp_path):
    async def run():
        db, repo, metrics = await setup(tmp_path)
        try:
            await repo.update(RolloutSettings(enabled=True, percentage=100, state='CANARY'),
                expected_version=0, actor='synthetic')
            original = result(); shadow = Agent(result(0, 'redis', 'out_of_stock'))
            output = await plane(repo, metrics, Agent(original), shadow).run(PRODUCTS, sample_key='x')
            assert output.configured_state == 'CANARY' and output.effective_state == 'OFF'
            assert output.report.primary is original and shadow.calls == 0
            assert output.error_codes == ('ROLLOUT_CANARY_NOT_ENABLED_IN_DEVELOPMENT',)
        finally:
            await db.engine.dispose()
    asyncio.run(run())


@pytest.mark.parametrize('mode', ['match', 'mismatch', 'unknown', 'timeout', 'failure', 'not_sampled'])
def test_metric_units_and_report_version(tmp_path, mode):
    async def run():
        db, repo, metrics = await setup(tmp_path)
        class Blocked:
            async def run(self, **kwargs):
                await asyncio.Event().wait()
        try:
            await repo.update(RolloutSettings(enabled=True, percentage=0 if mode == 'not_sampled' else 100,
                state='SHADOW', shadow_timeout_ms=1 if mode == 'timeout' else 5000),
                expected_version=0, actor='synthetic')
            response = result()
            if mode == 'mismatch': response = result(0, 'redis', 'out_of_stock')
            if mode == 'unknown': response = result(None, 'unknown', 'unknown')
            if mode == 'failure': response = response.model_copy(update={'success': False})
            output = await plane(repo, metrics, shadow=Blocked() if mode == 'timeout' else Agent(response)).run(PRODUCTS, sample_key='x')
            totals = await metrics.totals(version=1)
            assert output.config_version == output.report.control_revision == 1
            assert totals.shadow_total == int(mode != 'not_sampled')
            assert totals.match == int(mode == 'match')
            assert totals.mismatch == int(mode in ('mismatch', 'unknown'))
            assert totals.unknown == int(mode == 'unknown')
            assert totals.timeout == int(mode == 'timeout')
            assert (await metrics.totals(version=0)).shadow_total == 0
        finally:
            await db.engine.dispose()
    asyncio.run(run())


def test_observation_idempotency_concurrency_and_recreation(tmp_path):
    async def run():
        db, repo, metrics = await setup(tmp_path)
        try:
            await repo.update(RolloutSettings(enabled=True, percentage=100, state='SHADOW'), expected_version=0, actor='synthetic')
            output = await plane(repo, metrics).run(PRODUCTS, sample_key='x')
            saved = await asyncio.gather(*(metrics.record(output.report, version=1, observation_id='same') for _ in range(8)))
            assert sum(saved) == 1
            await asyncio.gather(*(metrics.record(output.report, version=1, observation_id=f'event-{i}') for i in range(20)))
            assert (await InventoryRolloutMetrics(InventoryRolloutRepository(db)).totals()).match == 22
            with pytest.raises(RolloutObservationConflict):
                await metrics.record(output.report.model_copy(update={'outcome': 'SHADOW_ERROR', 'comparisons': ()}), version=1, observation_id='same')
            with pytest.raises(ValueError, match='VERSION_MISMATCH'):
                await metrics.record(output.report, version=0, observation_id='bad')
        finally:
            await db.engine.dispose()
    asyncio.run(run())


def test_config_failure_fail_closed_and_unknown_program_error_propagates(tmp_path):
    async def run():
        db = DatabaseService('sqlite+aiosqlite:///' + str(tmp_path / 'missing-tables.db'))
        repo = InventoryRolloutRepository(db)
        try:
            original = result(); shadow = Agent(result())
            output = await plane(repo, InventoryRolloutMetrics(repo), Agent(original), shadow).run(PRODUCTS, sample_key='x')
            assert output.report.primary is original and shadow.calls == 0
            assert not output.metrics_saved and output.error_codes == ('ROLLOUT_CONFIG_UNAVAILABLE',)
            async with db.engine.connect() as connection:
                assert await connection.run_sync(lambda c: inspect(c).get_table_names()) == []
            async def broken(): raise RuntimeError('synthetic-program-bug')
            repo.get_config = broken
            with pytest.raises(RuntimeError, match='synthetic-program-bug'):
                await plane(repo, InventoryRolloutMetrics(repo)).run(PRODUCTS, sample_key='x')
        finally:
            await db.engine.dispose()
    asyncio.run(run())


def test_metrics_failure_does_not_claim_saved(tmp_path):
    async def run():
        db, repo, metrics = await setup(tmp_path)
        try:
            async with db.engine.begin() as connection:
                await connection.execute(text('DROP TABLE inventory_rollout_metrics'))
            output = await plane(repo, metrics).run(PRODUCTS, sample_key='x')
            assert output.report.primary.success and not output.metrics_saved
            assert output.error_codes == ('ROLLOUT_METRICS_NOT_SAVED',)
        finally:
            await db.engine.dispose()
    asyncio.run(run())


def test_database_constraints_and_transaction_failure_preserve_head(tmp_path):
    async def run():
        db, repo, _ = await setup(tmp_path)
        try:
            with pytest.raises(IntegrityError):
                async with db.engine.begin() as connection:
                    await connection.execute(text("INSERT INTO inventory_rollout_config VALUES (1,1,200,'SHADOW',5000,'synthetic','time')"))
            assert (await repo.get_config()).version == 0
            async with db.engine.begin() as connection:
                await connection.execute(text("CREATE TRIGGER reject_revision BEFORE INSERT ON inventory_rollout_config WHEN NEW.version > 0 BEGIN SELECT RAISE(ABORT, 'synthetic'); END"))
            with pytest.raises(IntegrityError):
                await repo.rollback(expected_version=0, actor='synthetic')
            assert len(await repo.history()) == 1
        finally:
            await db.engine.dispose()
    asyncio.run(run())


def test_inflight_observation_retains_used_revision_after_rollback(tmp_path):
    async def run():
        db, repo, metrics = await setup(tmp_path)
        entered, release = asyncio.Event(), asyncio.Event()
        class Shadow:
            async def run(self, **kwargs):
                entered.set()
                await release.wait()
                return result()
        try:
            await repo.update(RolloutSettings(enabled=True, percentage=100, state='SHADOW'), expected_version=0, actor='synthetic')
            controller = plane(repo, metrics, shadow=Shadow())
            task = asyncio.create_task(controller.run(PRODUCTS, sample_key='x'))
            await entered.wait()
            await InventoryRolloutRepository(db).rollback(expected_version=1, actor='synthetic')
            release.set()
            old = await task
            assert old.config_version == 1 and old.report.primary.success
            assert (await metrics.totals(version=1)).shadow_total == 1
            new = await controller.run(PRODUCTS, sample_key='x')
            assert new.config_version == 2 and new.report.outcome == 'DISABLED'
            assert (await metrics.totals(version=2)).shadow_total == 0
        finally:
            await db.engine.dispose()
    asyncio.run(run())


def test_real_agent_adapters_with_fake_redis_and_temporary_sqlite(tmp_path):
    from agents.inventory_agent import InventoryAgent
    from services.inventory_query_service import InventoryQueryService, InventoryPolicyQueryService
    from services.inventory_read_policy import InventoryReadPolicyService
    from services.redis_inventory_v2 import RedisInventoryV2Service
    from tests.test_inventory_outbox_repository import setup as inventory_setup
    from tests.test_inventory_redis_v2_protocol import FakeRedis
    class MCP:
        async def call_tool(self, name, arguments):
            assert name == 'get_inventory_batch_stock'
            return {'stocks': {'P001': 10}, 'sources': {'P001': 'database'}}
    class NoLegacyRedis:
        async def get_batch_stock(self, ids):
            raise AssertionError('unexpected v1 fallback')
    async def run():
        db, repo, metrics = await setup(tmp_path)
        inventory = await inventory_setup(tmp_path)
        try:
            fake = FakeRedis()
            query = InventoryPolicyQueryService(InventoryReadPolicyService(inventory, RedisInventoryV2Service(fake)))
            old = InventoryQueryService(mcp_client=MCP(), redis_service=NoLegacyRedis(), mcp_enabled=True)
            await repo.update(RolloutSettings(enabled=True, percentage=100, state='SHADOW'), expected_version=0, actor='synthetic')
            output = await plane(repo, metrics, InventoryAgent(inventory_query_service=old),
                InventoryAgent(inventory_query_service=query)).run(PRODUCTS, sample_key='x')
            assert output.report.primary.success and output.report.shadow.success
            assert output.report.comparisons[0].match
            assert (await metrics.totals()).match == 1
            assert (await inventory.get_inventory('P001')).stock == 10
        finally:
            await inventory.close()
            await db.engine.dispose()
    asyncio.run(run())
