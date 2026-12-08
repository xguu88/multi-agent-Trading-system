"""Independent simulated Runtime: temporary SQLite, fake dependencies only."""
import asyncio

import pytest
from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError,OperationalError

from models.database_models import Base
from models.inventory_rollout_config import RolloutSettings
from services.inventory_deployment_adapter import InventoryDeploymentAdapter,DeploymentIdempotencyConflict
from tests.test_inventory_rollout_control_plane import setup


async def enable(repo,percentage=25):
    return await repo.update(RolloutSettings(enabled=True,state='SHADOW',percentage=percentage),
        expected_version=(await repo.get_config()).version,actor='synthetic')


async def apply(adapter,*,version=1,key='synthetic-key',revision=0,env='sim-dev',actor='synthetic'):
    return await adapter.apply(environment=env,config_version=version,idempotency_key=key,
        expected_runtime_revision=revision,actor=actor)


def test_config_not_runtime_until_explicit_atomic_apply(tmp_path):
    async def run():
        db,repo,_ = await setup(tmp_path)
        try:
            adapter = InventoryDeploymentAdapter(repo)
            config = await enable(repo)
            assert (await adapter.runtime('sim-dev')).applied_version is None
            assert (await adapter.status('sim-dev')).status=='UNINITIALIZED'
            before = await repo.history()
            receipt = await apply(adapter)
            runtime = await adapter.runtime('sim-dev')
            assert receipt.apply_status=='SIMULATED_APPLIED' and runtime.applied_version==1
            assert runtime.runtime_revision==1 and runtime.applied_config==config and runtime.last_apply_id==receipt.apply_id
            assert (await adapter.status('sim-dev')).in_sync
            assert [a.action for a in await adapter.audit(receipt.apply_id)]==['APPLIED']
            assert await repo.history()==before
            assert 'inventory_deployment_runtime' not in Base.metadata.tables
        finally: await db.close()
    asyncio.run(run())


def test_version_zero_off_is_real_applied_evidence_not_missing(tmp_path):
    async def run():
        db,repo,_ = await setup(tmp_path)
        try:
            adapter = InventoryDeploymentAdapter(repo)
            receipt = await apply(adapter,version=0)
            assert receipt.apply_status=='SIMULATED_APPLIED'
            runtime = await adapter.runtime('sim-dev')
            assert runtime.applied_version==0 and not runtime.applied_config.enabled
            assert (await adapter.status('sim-dev')).status=='ALIGNED'
        finally: await db.close()
    asyncio.run(run())


def test_idempotent_apply_receipt_does_not_reapply_old_runtime(tmp_path):
    async def run():
        db,repo,_ = await setup(tmp_path)
        try:
            adapter = InventoryDeploymentAdapter(repo)
            await enable(repo)
            first = await apply(adapter)
            assert await apply(adapter)==first and len(await adapter.history(environment='sim-dev'))==1
            await enable(repo,50)
            assert (await adapter.status('sim-dev')).status=='VERSION_MISMATCH'
            second = await apply(adapter,version=2,key='next-key',revision=1)
            assert second.after_revision==2
            assert await apply(adapter)==first
            assert (await adapter.runtime('sim-dev')).applied_version==2
            assert len(await adapter.audit(first.apply_id))==1
        finally: await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('field,value',[('version',2),('revision',1),('actor','other-actor')])
def test_same_key_different_fingerprint_rejected(tmp_path,field,value):
    async def run():
        db,repo,_ = await setup(tmp_path)
        try:
            await enable(repo); adapter = InventoryDeploymentAdapter(repo)
            await apply(adapter)
            kwargs = {'version':1,'revision':0,'actor':'synthetic'}; kwargs[field]=value
            before = await adapter.runtime('sim-dev')
            with pytest.raises(DeploymentIdempotencyConflict): await apply(adapter,**kwargs)
            assert await adapter.runtime('sim-dev')==before
            assert len(await adapter.history(environment='sim-dev'))==1
        finally: await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('case,code',[('missing','DEPLOYMENT_CONFIG_NOT_FOUND'),
    ('stale','DEPLOYMENT_CONFIG_NOT_CURRENT'),('revision','DEPLOYMENT_RUNTIME_REVISION_CONFLICT'),
    ('already_applied','DEPLOYMENT_VERSION_ALREADY_APPLIED'),('canary','DEPLOYMENT_CANARY_NOT_SUPPORTED')])
def test_business_failures_preserve_runtime_and_are_idempotent(tmp_path,case,code):
    async def run():
        db,repo,_ = await setup(tmp_path)
        try:
            adapter = InventoryDeploymentAdapter(repo)
            await enable(repo)
            if case in ('revision','already_applied'): await apply(adapter,key='baseline')
            if case=='canary':
                await repo.update(RolloutSettings(enabled=True,state='CANARY',percentage=25),expected_version=1,actor='synthetic')
            before = await adapter.runtime('sim-dev'); config_before = await repo.history()
            version = 999 if case=='missing' else 0 if case=='stale' else 2 if case=='canary' else 1
            revision = 1 if case=='already_applied' else 0
            result = await apply(adapter,version=version,revision=revision)
            assert result.apply_status=='FAILED' and result.error_code==code
            assert result.after_revision==result.before_revision and result.after_version==result.before_version
            assert await adapter.runtime('sim-dev')==before and await repo.history()==config_before
            assert await apply(adapter,version=version,revision=revision)==result
            assert [a.action for a in await adapter.audit(result.apply_id)]==['APPLY_FAILED']
        finally: await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('table',['inventory_deployment_apply','inventory_deployment_runtime','inventory_deployment_audit'])
def test_sql_fault_rolls_back_runtime_receipt_and_audit(tmp_path,table):
    async def run():
        db,repo,_ = await setup(tmp_path)
        try:
            await enable(repo); adapter = InventoryDeploymentAdapter(repo)
            async with db.engine.begin() as conn:
                await conn.execute(text(f"CREATE TRIGGER reject_deployment BEFORE INSERT ON {table} BEGIN SELECT RAISE(ABORT,'synthetic'); END"))
            before = await adapter.runtime('sim-dev')
            with pytest.raises(IntegrityError): await apply(adapter)
            assert await adapter.runtime('sim-dev')==before
            assert await adapter.history(environment='sim-dev')==()
        finally: await db.close()
    asyncio.run(run())


def test_update_fault_keeps_previously_applied_runtime(tmp_path):
    async def run():
        db,repo,_ = await setup(tmp_path)
        try:
            await enable(repo); adapter = InventoryDeploymentAdapter(repo)
            baseline = await apply(adapter); before = await adapter.runtime('sim-dev')
            await enable(repo,50)
            async with db.engine.begin() as conn:
                await conn.execute(text("CREATE TRIGGER reject_runtime_update BEFORE UPDATE ON inventory_deployment_runtime BEGIN SELECT RAISE(ABORT,'synthetic'); END"))
            with pytest.raises(IntegrityError): await apply(adapter,version=2,revision=1,key='next')
            assert await adapter.runtime('sim-dev')==before
            assert await adapter.history(environment='sim-dev')==(baseline,)
        finally: await db.close()
    asyncio.run(run())


def test_environments_are_isolated_and_same_key_is_scoped(tmp_path):
    async def run():
        db,repo,_ = await setup(tmp_path)
        try:
            await enable(repo); adapter = InventoryDeploymentAdapter(repo)
            first,second = await apply(adapter,env='sim-a'),await apply(adapter,env='sim-b')
            assert first.apply_id!=second.apply_id
            await enable(repo,50); await apply(adapter,env='sim-a',version=2,revision=1,key='next')
            assert (await adapter.status('sim-a')).in_sync
            assert (await adapter.status('sim-b')).status=='VERSION_MISMATCH'
            assert (await adapter.runtime('sim-b')).applied_version==1
        finally: await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('same_key',[True,False])
def test_independent_engines_concurrent_apply(tmp_path,same_key):
    from services.database import DatabaseService
    from services.inventory_rollout_repository import InventoryRolloutRepository
    async def run():
        db,repo,_ = await setup(tmp_path)
        other = DatabaseService('sqlite+aiosqlite:///' + str(tmp_path/'control.db'))
        try:
            await enable(repo)
            first,second = InventoryDeploymentAdapter(repo),InventoryDeploymentAdapter(InventoryRolloutRepository(other))
            outputs = await asyncio.gather(apply(first,key='first'),apply(second,key='first' if same_key else 'second'))
            assert (await second.runtime('sim-dev')).runtime_revision==1
            if same_key: assert outputs[0]==outputs[1] and len(await second.history(environment='sim-dev'))==1
            else: assert sum(o.apply_status=='SIMULATED_APPLIED' for o in outputs)==1
        finally: await other.close(); await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('corruption',['content','evidence'])
def test_drift_detects_same_version_payload_or_receipt_mismatch(tmp_path,corruption):
    async def run():
        db,repo,_ = await setup(tmp_path)
        try:
            await enable(repo); adapter = InventoryDeploymentAdapter(repo)
            await apply(adapter)
            async with db.engine.begin() as conn:
                if corruption=='content': await conn.execute(text('UPDATE inventory_rollout_config SET percentage=50 WHERE version=1'))
                else: await conn.execute(text("UPDATE inventory_deployment_apply SET environment='sim-other'"))
            status = await adapter.status('sim-dev')
            assert not status.in_sync and status.status==('CONTENT_MISMATCH' if corruption=='content' else 'EVIDENCE_MISMATCH')
        finally: await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('value',[-1,True,'1'])
def test_invalid_version_before_writes(tmp_path,value):
    async def run():
        db,repo,_ = await setup(tmp_path)
        try:
            adapter = InventoryDeploymentAdapter(repo)
            with pytest.raises(ValueError): await apply(adapter,version=value)
            assert await adapter.history(environment='sim-dev')==() and (await adapter.runtime('sim-dev')).applied_version is None
        finally: await db.close()
    asyncio.run(run())


def test_missing_schema_and_program_errors_do_not_claim_runtime_success(tmp_path):
    async def run():
        db,repo,_ = await setup(tmp_path)
        try:
            await enable(repo); adapter = InventoryDeploymentAdapter(repo)
            def broken(): raise RuntimeError('synthetic-program-error')
            adapter.clock = broken
            with pytest.raises(RuntimeError,match='synthetic-program-error'): await apply(adapter)
            assert (await adapter.runtime('sim-dev')).applied_version is None
            async with db.engine.begin() as conn:
                await conn.execute(text('DROP TABLE inventory_deployment_audit'))
            adapter.clock = InventoryDeploymentAdapter(repo).clock
            with pytest.raises(OperationalError): await apply(adapter)
            assert (await adapter.runtime('sim-dev')).applied_version is None
            assert await adapter.history(environment='sim-dev')==()
        finally: await db.close()
    asyncio.run(run())


def test_fake_redis_execution_and_approved_rollback_require_separate_apply(tmp_path):
    from agents.inventory_agent import InventoryAgent
    from services.inventory_query_service import InventoryPolicyQueryService
    from services.inventory_read_policy import InventoryReadPolicyService
    from services.redis_inventory_v2 import RedisInventoryV2Service
    from services.inventory_rollout_approval import InventoryRolloutApprovalService
    from services.inventory_rollout_guard import InventoryRolloutGuard
    from services.inventory_rollout_executor import InventoryRolloutExecutor
    from services.inventory_rollout_rollback_approval import InventoryRollbackApprovalService
    from models.inventory_rollout_guard_schema import GuardThresholds
    from tests.test_inventory_rollout_control_plane import plane
    from tests.test_inventory_rollout_service import PRODUCTS
    from tests.test_inventory_rollout_executor import approved
    from tests.test_inventory_rollout_rollback_approval import reviewed
    from tests.test_inventory_outbox_repository import setup as inventory_setup
    from tests.test_inventory_redis_v2_protocol import FakeRedis
    async def run():
        db,repo,metrics = await setup(tmp_path); inventory = await inventory_setup(tmp_path)
        try:
            await repo.update(RolloutSettings(enabled=True,state='SHADOW',percentage=100),expected_version=0,actor='synthetic')
            agent = InventoryAgent(inventory_query_service=InventoryPolicyQueryService(
                InventoryReadPolicyService(inventory,RedisInventoryV2Service(FakeRedis()))))
            await plane(repo,metrics,agent,agent).run(PRODUCTS,sample_key='synthetic')
            approval = await approved(InventoryRolloutApprovalService(repo,InventoryRolloutGuard(metrics,
                thresholds=GuardThresholds(min_shadow_requests=1,min_comparisons=1))))
            execution = await InventoryRolloutExecutor(repo).execute(approval.approval_id,percentage=25,actor='synthetic')
            adapter = InventoryDeploymentAdapter(repo)
            await apply(adapter,version=2)
            rollback_service = InventoryRollbackApprovalService(repo)
            proposal = await reviewed(rollback_service,execution.execution_id)
            rollback = await rollback_service.execute(proposal.proposal_id,actor='synthetic')
            assert rollback.new_version==3 and (await adapter.status('sim-dev')).status=='VERSION_MISMATCH'
            assert (await adapter.runtime('sim-dev')).applied_config.percentage==25
            await apply(adapter,version=3,revision=1,key='rollback-apply')
            assert (await adapter.status('sim-dev')).in_sync and (await adapter.runtime('sim-dev')).applied_config.percentage==100
            assert (await inventory.get_inventory('P001')).stock==10
        finally: await inventory.close(); await db.close()
    asyncio.run(run())


def test_invalid_config_snapshot_fails_closed_without_runtime_change(tmp_path):
    async def run():
        db,repo,_ = await setup(tmp_path)
        try:
            await enable(repo); adapter = InventoryDeploymentAdapter(repo)
            baseline = await apply(adapter); before = await adapter.runtime('sim-dev')
            await enable(repo,50)
            async with db.engine.begin() as conn:
                await conn.execute(text('UPDATE inventory_rollout_config SET actor=:bad WHERE version=2'),{'bad':'invalid\nactor'})
            with pytest.raises(ValidationError): await apply(adapter,version=2,key='next',revision=1)
            assert await adapter.runtime('sim-dev')==before
            assert await adapter.history(environment='sim-dev')==(baseline,)
        finally: await db.close()
    asyncio.run(run())
