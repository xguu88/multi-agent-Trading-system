"""Execution simulation on temporary SQLite; no live traffic or stock changes."""
import asyncio
from datetime import timedelta

import pytest
from pydantic import ValidationError
from sqlalchemy import select,text
from sqlalchemy.exc import IntegrityError,OperationalError

from models.database_models import Base
from models.inventory_rollout_config import RolloutSettings
from models.inventory_rollout_execution_schema import InventoryRolloutExecutionModel
from services.inventory_rollout_executor import InventoryRolloutExecutor
from tests.test_inventory_rollout_approval import prepare


async def approved(service):
    pending = await service.request_review(rollout_version=1,requested_by='synthetic')
    return await service.review(pending.approval_id,approval_status='APPROVED',reviewer='synthetic-reviewer')


def test_atomic_success_new_version_and_idempotent_receipt(tmp_path):
    async def run():
        db,repo,metrics,service = await prepare(tmp_path)
        try:
            approval = await approved(service)
            old = await repo.get_config(); counters = await metrics.totals()
            executor = InventoryRolloutExecutor(repo)
            output = await executor.execute(approval.approval_id,percentage=25,actor='synthetic-executor')
            assert output.execution_status=='SIMULATED_APPLIED'
            assert (output.source_version,output.target_version)==(1,2)
            current = await repo.get_config()
            assert current.percentage==25 and current.state==old.state and current.enabled==old.enabled
            assert current.shadow_timeout_ms==old.shadow_timeout_ms and current.version==2
            assert await executor.history(approval_id=approval.approval_id)==(output,)
            assert await executor.execute(approval.approval_id,percentage=25,actor='synthetic-executor')==output
            assert len(await repo.history())==3 and await metrics.totals()==counters
            assert 'inventory_rollout_execution' not in Base.metadata.tables
        finally: await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('case,code', [('missing','EXECUTION_APPROVAL_NOT_FOUND'),
    ('pending','EXECUTION_NOT_APPROVED'),('rejected','EXECUTION_NOT_APPROVED'),
    ('expired','EXECUTION_APPROVAL_EXPIRED'),('version','EXECUTION_VERSION_MISMATCH'),
    ('noop','EXECUTION_PERCENTAGE_UNCHANGED'),('corrupt','EXECUTION_APPROVAL_INVALID')])
def test_business_failures_are_recorded_without_config_changes(tmp_path,case,code):
    async def run():
        db,repo,_,service = await prepare(tmp_path)
        try:
            pending = await service.request_review(rollout_version=1,requested_by='synthetic')
            if case not in ('pending','missing','rejected'):
                await service.review(pending.approval_id,approval_status='APPROVED',reviewer='synthetic-reviewer')
            if case=='rejected': await service.review(pending.approval_id,approval_status='REJECTED',reviewer='synthetic-reviewer')
            if case=='version': await repo.update(RolloutSettings(enabled=True,state='SHADOW',percentage=90),expected_version=1,actor='synthetic')
            if case=='corrupt':
                async with db.engine.begin() as conn:
                    await conn.execute(text("UPDATE inventory_rollout_approval SET guard_snapshot='{}'"))
            executor = InventoryRolloutExecutor(repo,clock=(lambda:pending.expires_at) if case=='expired' else None)
            before = await repo.history()
            result = await executor.execute('missing' if case=='missing' else pending.approval_id,
                percentage=100 if case=='noop' else 25,actor='synthetic-executor')
            assert result.execution_status=='FAILED' and result.error_code==code and result.target_version is None
            assert await repo.history()==before and (await executor.history())[0]==result
        finally: await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('stage', ['config_insert','history_insert'])
def test_sql_fault_rolls_back_config_and_execution_together(tmp_path,stage):
    async def run():
        db,repo,_,service = await prepare(tmp_path)
        try:
            approval = await approved(service)
            before = await repo.history()
            table = 'inventory_rollout_config' if stage=='config_insert' else 'inventory_rollout_execution'
            async with db.engine.begin() as conn:
                await conn.execute(text(f"CREATE TRIGGER reject_write BEFORE INSERT ON {table} BEGIN SELECT RAISE(ABORT,'synthetic'); END"))
            executor = InventoryRolloutExecutor(repo)
            with pytest.raises(IntegrityError):
                await executor.execute(approval.approval_id,percentage=25,actor='synthetic-executor')
            assert await repo.history()==before and await executor.history()==()
        finally: await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('conflict', ['percentage','actor'])
def test_consumed_approval_cannot_be_reused_for_new_change(tmp_path,conflict):
    async def run():
        db,repo,_,service = await prepare(tmp_path)
        try:
            approval = await approved(service); executor = InventoryRolloutExecutor(repo)
            await executor.execute(approval.approval_id,percentage=25,actor='synthetic-executor')
            result = await executor.execute(approval.approval_id,percentage=50 if conflict=='percentage' else 25,
                actor='other-executor' if conflict=='actor' else 'synthetic-executor')
            assert result.execution_status=='FAILED' and result.error_code=='EXECUTION_APPROVAL_ALREADY_USED'
            assert (await repo.get_config()).percentage==25 and len(await repo.history())==3
        finally: await db.close()
    asyncio.run(run())


def test_concurrent_same_approval_applies_once(tmp_path):
    async def run():
        db,repo,_,service = await prepare(tmp_path)
        try:
            approval = await approved(service); executor = InventoryRolloutExecutor(repo)
            results = await asyncio.gather(*(executor.execute(approval.approval_id,percentage=25,actor='synthetic-executor') for _ in range(5)))
            assert len({r.execution_id for r in results})==1
            assert len(await executor.history())==1 and (await repo.get_config()).version==2
        finally: await db.close()
    asyncio.run(run())


def test_two_approved_records_for_one_version_cannot_both_apply(tmp_path):
    async def run():
        db,repo,_,service = await prepare(tmp_path)
        try:
            approvals = [await approved(service),await approved(service)]
            executor = InventoryRolloutExecutor(repo)
            results = await asyncio.gather(*(executor.execute(a.approval_id,percentage=p,actor='synthetic-executor')
                for a,p in zip(approvals,(25,50))))
            assert sum(r.execution_status=='SIMULATED_APPLIED' for r in results)==1
            assert sum(r.error_code=='EXECUTION_VERSION_MISMATCH' for r in results)==1
            assert (await repo.get_config()).version==2
        finally: await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('percentage', [-1,101,True,'25',25.5])
def test_percentage_validation_before_writes(tmp_path,percentage):
    async def run():
        db,repo,_,service = await prepare(tmp_path)
        try:
            approval = await approved(service); executor = InventoryRolloutExecutor(repo)
            before = await repo.history()
            with pytest.raises(ValidationError):
                await executor.execute(approval.approval_id,percentage=percentage,actor='synthetic')
            assert await repo.history()==before and await executor.history()==()
        finally: await db.close()
    asyncio.run(run())


def test_independent_engine_reads_persistent_execution_and_config(tmp_path):
    from services.database import DatabaseService
    from services.inventory_rollout_repository import InventoryRolloutRepository
    async def run():
        db,repo,_,service = await prepare(tmp_path)
        other = DatabaseService('sqlite+aiosqlite:///' + str(tmp_path/'control.db'))
        try:
            approval = await approved(service)
            result = await InventoryRolloutExecutor(repo).execute(approval.approval_id,percentage=0,actor='synthetic')
            replica = InventoryRolloutRepository(other)
            assert (await replica.get_config()).percentage==0
            assert await InventoryRolloutExecutor(replica).history()==(result,)
        finally: await other.close(); await db.close()
    asyncio.run(run())


def test_missing_execution_table_does_not_change_config(tmp_path):
    async def run():
        db,repo,_,service = await prepare(tmp_path)
        try:
            approval = await approved(service); before = await repo.history()
            async with db.engine.begin() as conn:
                await conn.execute(text('DROP TABLE inventory_rollout_execution'))
            with pytest.raises(OperationalError):
                await InventoryRolloutExecutor(repo).execute(approval.approval_id,percentage=25,actor='synthetic')
            assert await repo.history()==before
        finally: await db.close()
    asyncio.run(run())


def test_fake_redis_chain_still_keeps_inventory_and_primary_unchanged(tmp_path):
    from agents.inventory_agent import InventoryAgent
    from services.inventory_query_service import InventoryPolicyQueryService
    from services.inventory_read_policy import InventoryReadPolicyService
    from services.redis_inventory_v2 import RedisInventoryV2Service
    from services.inventory_rollout_approval import InventoryRolloutApprovalService
    from services.inventory_rollout_guard import InventoryRolloutGuard
    from models.inventory_rollout_guard_schema import GuardThresholds
    from tests.test_inventory_rollout_control_plane import setup,plane
    from tests.test_inventory_rollout_service import PRODUCTS
    from tests.test_inventory_shadow_observation import enable
    from tests.test_inventory_outbox_repository import setup as inventory_setup
    from tests.test_inventory_redis_v2_protocol import FakeRedis
    async def run():
        db,repo,metrics = await setup(tmp_path); inventory = await inventory_setup(tmp_path)
        try:
            agent = InventoryAgent(inventory_query_service=InventoryPolicyQueryService(
                InventoryReadPolicyService(inventory,RedisInventoryV2Service(FakeRedis()))))
            await enable(repo)
            output = await plane(repo,metrics,agent,agent).run(PRODUCTS,sample_key='synthetic')
            service = InventoryRolloutApprovalService(repo,InventoryRolloutGuard(metrics,
                thresholds=GuardThresholds(min_shadow_requests=1,min_comparisons=1)))
            approval = await approved(service)
            result = await InventoryRolloutExecutor(repo).execute(approval.approval_id,percentage=50,actor='synthetic')
            assert result.execution_status=='SIMULATED_APPLIED' and output.report.primary.success
            assert (await inventory.get_inventory('P001')).stock==10
        finally: await inventory.close(); await db.close()
    asyncio.run(run())


def test_cross_engine_concurrent_execution_applies_once(tmp_path):
    from services.database import DatabaseService
    from services.inventory_rollout_repository import InventoryRolloutRepository
    async def run():
        db,repo,_,service = await prepare(tmp_path)
        other = DatabaseService('sqlite+aiosqlite:///' + str(tmp_path/'control.db'))
        try:
            approval = await approved(service)
            first,second = InventoryRolloutExecutor(repo),InventoryRolloutExecutor(InventoryRolloutRepository(other))
            outputs = await asyncio.gather(*(ex.execute(approval.approval_id,percentage=25,actor='synthetic') for ex in (first,second)))
            assert outputs[0]==outputs[1] and len(await first.history())==1
            assert (await repo.get_config()).version==2
        finally: await other.close(); await db.close()
    asyncio.run(run())


def test_unknown_program_error_is_not_logged_as_success_or_swallowed(tmp_path):
    async def run():
        db,repo,_,service = await prepare(tmp_path)
        def broken_clock(): raise RuntimeError('synthetic-program-error')
        try:
            approval = await approved(service); executor = InventoryRolloutExecutor(repo,clock=broken_clock)
            before = await repo.history()
            with pytest.raises(RuntimeError,match='synthetic-program-error'):
                await executor.execute(approval.approval_id,percentage=25,actor='synthetic')
            assert await repo.history()==before and await executor.history()==()
        finally: await db.close()
    asyncio.run(run())
