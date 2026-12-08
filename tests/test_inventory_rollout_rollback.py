"""Rollback simulation only: temporary SQLite, Fake Redis and synthetic actors."""
import asyncio

import pytest
from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError, OperationalError

from models.database_models import Base
from models.inventory_rollout_config import RolloutSettings
from services.inventory_rollout_executor import InventoryRolloutExecutor
from services.inventory_rollout_rollback import InventoryRolloutRollbackService
from services.inventory_rollout_rollback_approval import InventoryRollbackApprovalService
from models.inventory_rollout_rollback_approval_schema import RollbackProposalError
from tests.test_inventory_rollout_approval import prepare
from tests.test_inventory_rollout_executor import approved


async def executed(tmp_path):
    db, repo, metrics, approval_service = await prepare(tmp_path)
    approval = await approved(approval_service)
    executor = InventoryRolloutExecutor(repo)
    execution = await executor.execute(approval.approval_id, percentage=25, actor='synthetic-executor')
    return db, repo, metrics, executor, execution


async def authorize(repo,execution_id):
    service = InventoryRollbackApprovalService(repo)
    proposal = await service.propose(execution_id,requested_by='synthetic-requester')
    reviewed = await service.review(proposal.proposal_id,approval_status='APPROVED',reviewer='synthetic-reviewer')
    assert reviewed.approval_status=='APPROVED'
    return proposal.proposal_id


def test_restore_full_config_as_new_version_and_keep_all_history(tmp_path):
    async def run():
        db, repo, metrics, executor, execution = await executed(tmp_path)
        try:
            before = await repo.history(); counts = await metrics.totals()
            source = before[execution.source_version]
            service = InventoryRolloutRollbackService(repo)
            proposal_id = await authorize(repo,execution.execution_id)
            receipt = await service.rollback(execution.execution_id, actor='synthetic-rollback',proposal_id=proposal_id)
            assert receipt.rollback_status == 'SIMULATED_ROLLED_BACK'
            assert (receipt.head_version, receipt.restore_version, receipt.new_version) == (2, 1, 3)
            after = await repo.history()
            assert after[:-1] == before
            current = after[-1]
            assert (current.percentage, current.enabled, current.state, current.shadow_timeout_ms) == (
                source.percentage, source.enabled, source.state, source.shadow_timeout_ms)
            assert current.actor == 'synthetic-rollback' and current.version == 3
            assert await service.history(execution_id=execution.execution_id) == (receipt,)
            assert await executor.history() == (execution,) and await metrics.totals() == counts
            assert 'inventory_rollout_rollback' not in Base.metadata.tables
        finally: await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('case,code', [('missing', 'ROLLBACK_EXECUTION_NOT_FOUND'),
    ('failed', 'ROLLBACK_EXECUTION_NOT_APPLIED'), ('stale_head', 'ROLLBACK_HEAD_VERSION_MISMATCH'),
    ('changed_head', 'ROLLBACK_EXECUTION_CONFIG_MISMATCH'), ('changed_source', 'ROLLBACK_EXECUTION_CONFIG_MISMATCH')])
def test_business_failure_records_audit_and_never_changes_config(tmp_path, case, code):
    async def run():
        db, repo, _, executor, execution = await executed(tmp_path)
        try:
            execution_id = execution.execution_id
            if case == 'missing': execution_id = 'unknown-synthetic'
            if case == 'failed':
                failed = await executor.execute('unknown-approval', percentage=50, actor='synthetic')
                execution_id = failed.execution_id
            if case in ('missing','failed'):
                before = await repo.history()
                with pytest.raises(RollbackProposalError,match=code):
                    await authorize(repo,execution_id)
                assert await repo.history()==before
                return
            proposal_id = await authorize(repo,execution_id)
            if case == 'stale_head':
                await repo.update(RolloutSettings(enabled=True, state='SHADOW', percentage=50), expected_version=2, actor='synthetic')
            if case in ('changed_head', 'changed_source'):
                async with db.engine.begin() as conn:
                    await conn.execute(text('UPDATE inventory_rollout_config SET percentage=60 WHERE version=:v'),
                        {'v': 2 if case == 'changed_head' else 1})
            before = await repo.history()
            service = InventoryRolloutRollbackService(repo)
            result = await service.rollback(execution_id, actor='synthetic-rollback',proposal_id=proposal_id)
            assert result.rollback_status == 'FAILED' and result.error_code == code and result.new_version is None
            assert await repo.history() == before and await service.history() == (result,)
        finally: await db.close()
    asyncio.run(run())


def test_missing_restore_target_detected_on_corrupted_temporary_database(tmp_path):
    async def run():
        db, repo, _, _, execution = await executed(tmp_path)
        try:
            proposal_id = await authorize(repo,execution.execution_id)
            # Explicit fault injection on TEMPORARY DB only: remove the referenced
            # source despite FKs, then restore enforcement before invoking service.
            async with db.engine.begin() as conn:
                await conn.execute(text('PRAGMA foreign_keys=OFF'))
                await conn.execute(text('DELETE FROM inventory_rollout_config WHERE version=1'))
            async with db.engine.connect() as conn:
                await conn.execute(text('PRAGMA foreign_keys=ON'))
                assert (await conn.execute(text('PRAGMA foreign_keys'))).scalar_one() == 1
            before = await repo.history()
            result = await InventoryRolloutRollbackService(repo).rollback(execution.execution_id, actor='synthetic',proposal_id=proposal_id)
            assert result.rollback_status == 'FAILED' and result.error_code == 'ROLLBACK_TARGET_VERSION_NOT_FOUND'
            assert result.restore_version == 1 and await repo.history() == before
        finally: await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('stage', ['config_insert', 'audit_insert'])
def test_sql_fault_rolls_back_config_and_audit_atomically(tmp_path, stage):
    async def run():
        db, repo, _, _, execution = await executed(tmp_path)
        try:
            proposal_id = await authorize(repo,execution.execution_id)
            before = await repo.history()
            table = 'inventory_rollout_config' if stage == 'config_insert' else 'inventory_rollout_rollback'
            async with db.engine.begin() as conn:
                await conn.execute(text(f"CREATE TRIGGER reject_rollback BEFORE INSERT ON {table} BEGIN SELECT RAISE(ABORT,'synthetic'); END"))
            service = InventoryRolloutRollbackService(repo)
            with pytest.raises(IntegrityError):
                await service.rollback(execution.execution_id, actor='synthetic',proposal_id=proposal_id)
            assert await repo.history() == before and await service.history() == ()
        finally: await db.close()
    asyncio.run(run())


def test_idempotent_rollback_does_not_overwrite_later_changes(tmp_path):
    async def run():
        db, repo, _, _, execution = await executed(tmp_path)
        try:
            service = InventoryRolloutRollbackService(repo)
            proposal_id = await authorize(repo,execution.execution_id)
            receipt = await service.rollback(execution.execution_id, actor='synthetic',proposal_id=proposal_id)
            await repo.update(RolloutSettings(enabled=True, state='SHADOW', percentage=80), expected_version=3, actor='synthetic')
            assert await service.rollback(execution.execution_id, actor='synthetic',proposal_id=proposal_id) == receipt
            assert (await repo.get_config()).version == 4 and (await repo.get_config()).percentage == 80
            with pytest.raises(RollbackProposalError,match='APPROVAL_CONSUMED'):
                await service.rollback(execution.execution_id, actor='different-actor',proposal_id=proposal_id)
            assert (await repo.get_config()).version == 4
        finally: await db.close()
    asyncio.run(run())


def test_concurrent_same_execution_rollback_creates_one_version(tmp_path):
    async def run():
        db, repo, _, _, execution = await executed(tmp_path)
        try:
            service = InventoryRolloutRollbackService(repo)
            proposal_id = await authorize(repo,execution.execution_id)
            outputs = await asyncio.gather(*(service.rollback(execution.execution_id, actor='synthetic',proposal_id=proposal_id) for _ in range(5)))
            assert len({o.rollback_id for o in outputs}) == 1
            assert len(await service.history()) == 1 and (await repo.get_config()).version == 3
        finally: await db.close()
    asyncio.run(run())


def test_independent_engines_persist_and_serialize_rollback(tmp_path):
    from services.database import DatabaseService
    from services.inventory_rollout_repository import InventoryRolloutRepository
    async def run():
        db, repo, _, _, execution = await executed(tmp_path)
        other = DatabaseService('sqlite+aiosqlite:///' + str(tmp_path / 'control.db'))
        try:
            replica = InventoryRolloutRepository(other)
            first, second = InventoryRolloutRollbackService(repo), InventoryRolloutRollbackService(replica)
            proposal_id = await authorize(repo,execution.execution_id)
            outputs = await asyncio.gather(*(s.rollback(execution.execution_id, actor='synthetic',proposal_id=proposal_id) for s in (first, second)))
            assert outputs[0] == outputs[1] and (await replica.get_config()).version == 3
            assert await second.history() == (outputs[0],)
        finally: await other.close(); await db.close()
    asyncio.run(run())


def test_missing_audit_schema_never_changes_config(tmp_path):
    async def run():
        db, repo, _, _, execution = await executed(tmp_path)
        try:
            proposal_id = await authorize(repo,execution.execution_id)
            before = await repo.history()
            async with db.engine.begin() as conn:
                await conn.execute(text('DROP TABLE inventory_rollout_rollback'))
            with pytest.raises(OperationalError):
                await InventoryRolloutRollbackService(repo).rollback(execution.execution_id, actor='synthetic',proposal_id=proposal_id)
            assert await repo.history() == before
        finally: await db.close()
    asyncio.run(run())


def test_input_and_unknown_program_error_do_not_create_versions(tmp_path):
    async def run():
        db, repo, _, _, execution = await executed(tmp_path)
        def broken(): raise RuntimeError('synthetic-program-error')
        try:
            service = InventoryRolloutRollbackService(repo)
            proposal_id = await authorize(repo,execution.execution_id)
            before = await repo.history()
            with pytest.raises(ValidationError): await service.rollback('', actor='synthetic')
            with pytest.raises(ValidationError): await service.rollback(execution.execution_id, actor='invalid\nactor')
            with pytest.raises(RuntimeError, match='synthetic-program-error'):
                await InventoryRolloutRollbackService(repo, clock=broken).rollback(execution.execution_id, actor='synthetic',proposal_id=proposal_id)
            assert await repo.history() == before and await service.history() == ()
        finally: await db.close()
    asyncio.run(run())


def test_fake_redis_chain_restores_config_not_stock_or_agent_business(tmp_path):
    from agents.inventory_agent import InventoryAgent
    from services.inventory_query_service import InventoryPolicyQueryService
    from services.inventory_read_policy import InventoryReadPolicyService
    from services.redis_inventory_v2 import RedisInventoryV2Service
    from services.inventory_rollout_approval import InventoryRolloutApprovalService
    from services.inventory_rollout_guard import InventoryRolloutGuard
    from models.inventory_rollout_guard_schema import GuardThresholds
    from tests.test_inventory_rollout_control_plane import setup, plane
    from tests.test_inventory_rollout_service import PRODUCTS
    from tests.test_inventory_shadow_observation import enable
    from tests.test_inventory_outbox_repository import setup as inventory_setup
    from tests.test_inventory_redis_v2_protocol import FakeRedis
    async def run():
        db, repo, metrics = await setup(tmp_path); inventory = await inventory_setup(tmp_path)
        try:
            fake = FakeRedis()
            agent = InventoryAgent(inventory_query_service=InventoryPolicyQueryService(
                InventoryReadPolicyService(inventory, RedisInventoryV2Service(fake))))
            await enable(repo)
            observed = await plane(repo, metrics, agent, agent).run(PRODUCTS, sample_key='synthetic')
            service = InventoryRolloutApprovalService(repo, InventoryRolloutGuard(metrics,
                thresholds=GuardThresholds(min_shadow_requests=1, min_comparisons=1)))
            approval = await approved(service)
            execution = await InventoryRolloutExecutor(repo).execute(approval.approval_id, percentage=25, actor='synthetic')
            proposal_id = await authorize(repo,execution.execution_id)
            receipt = await InventoryRolloutRollbackService(repo).rollback(execution.execution_id, actor='synthetic',proposal_id=proposal_id)
            assert receipt.rollback_status == 'SIMULATED_ROLLED_BACK' and (await repo.get_config()).percentage == 100
            assert observed.report.primary.success and (await inventory.get_inventory('P001')).stock == 10
        finally: await inventory.close(); await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('bad_record,code', [('execution','ROLLBACK_EXECUTION_INVALID'),('target','ROLLBACK_TARGET_INVALID')])
def test_corrupt_record_does_not_generate_rollback_version(tmp_path, bad_record, code):
    async def run():
        db, repo, _, _, execution = await executed(tmp_path)
        try:
            proposal_id = await authorize(repo,execution.execution_id)
            async with db.engine.begin() as conn:
                if bad_record == 'execution':
                    await conn.execute(text("UPDATE inventory_rollout_execution SET actor=:bad"), {'bad':'invalid\nactor'})
                else:
                    await conn.execute(text("UPDATE inventory_rollout_config SET actor=:bad WHERE version=1"), {'bad':'invalid\nactor'})
            # Query raw head only: repository history appropriately refuses a bad
            # historical schema and is not evidence of successful rollback.
            before = (await repo.get_config()).version
            output = await InventoryRolloutRollbackService(repo).rollback(execution.execution_id, actor='synthetic',proposal_id=proposal_id)
            assert output.rollback_status == 'FAILED' and output.error_code == code
            assert (await repo.get_config()).version == before
        finally: await db.close()
    asyncio.run(run())
