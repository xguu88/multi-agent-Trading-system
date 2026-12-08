"""Snapshot reconciliation only; temporary SQLite, synthetic data and FakeRedis."""
import asyncio

import pytest
from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError,OperationalError

from models.database_models import Base
from models.inventory_runtime_reconciliation_schema import ReconciliationDetails
from services.inventory_runtime_reconciler import RuntimeReconciler
from services.inventory_deployment_adapter import InventoryDeploymentAdapter
from tests.test_inventory_rollout_control_plane import setup
from tests.test_inventory_deployment_adapter import enable,apply


async def ready(tmp_path):
    db,repo,metrics = await setup(tmp_path)
    await enable(repo)
    adapter = InventoryDeploymentAdapter(repo)
    receipt = await apply(adapter)
    return db,repo,metrics,adapter,receipt


async def source_rows(db):
    # Synthetic temporary tables only; no real user/order/inventory reads.
    async with db.engine.connect() as connection:
        sources = []
        for table in ('inventory_rollout_config','inventory_deployment_runtime','inventory_deployment_apply'):
            rows = (await connection.execute(text('SELECT * FROM '+table+' ORDER BY 1'))).all()
            sources.append(tuple(rows))
        return tuple(sources)


def test_aligned_persisted_audit_and_no_source_changes(tmp_path):
    async def run():
        db,repo,_,_,_ = await ready(tmp_path)
        try:
            reconciler = RuntimeReconciler(repo)
            before = await source_rows(db)
            result = await reconciler.reconcile('sim-dev')
            assert result.status=='ALIGNED' and (result.config_version,result.runtime_version,result.runtime_revision)==(1,1,1)
            assert result.details_snapshot.mismatch_types==()
            assert await reconciler.history('sim-dev')==(result,)
            audit = await reconciler.audit('sim-dev')
            assert len(audit)==1 and audit[0].audit_id==result.reconciliation_id and audit[0].status=='ALIGNED'
            assert await source_rows(db)==before
            assert 'inventory_runtime_reconciliation' not in Base.metadata.tables
            assert 'inventory_runtime_reconciliation_audit' not in Base.metadata.tables
        finally: await db.close()
    asyncio.run(run())


def test_missing_runtime_not_created_and_config_missing_not_invented(tmp_path):
    async def run():
        db,repo,_ = await setup(tmp_path)
        try:
            reconciler = RuntimeReconciler(repo)
            missing = await reconciler.reconcile('sim-dev')
            assert missing.status=='MISSING_RUNTIME' and missing.runtime_version is None and missing.runtime_revision is None
            async with db.engine.begin() as conn:
                assert (await conn.execute(text('SELECT COUNT(*) FROM inventory_deployment_runtime'))).scalar_one()==0
                await conn.execute(text('DELETE FROM inventory_rollout_config'))
            before = await source_rows(db)
            no_config = await reconciler.reconcile('sim-dev')
            assert no_config.status=='CONFIG_MISSING' and no_config.config_version is None
            assert await source_rows(db)==before
        finally: await db.close()
    asyncio.run(run())


def test_stale_version_stays_stale_until_explicit_apply(tmp_path):
    async def run():
        db,repo,_,adapter,_ = await ready(tmp_path)
        try:
            reconciler = RuntimeReconciler(repo)
            first = await reconciler.reconcile('sim-dev')
            await enable(repo,50)
            before = await source_rows(db)
            stale = await reconciler.reconcile('sim-dev')
            assert stale.status=='STALE_VERSION' and (stale.config_version,stale.runtime_version)==(2,1)
            assert await source_rows(db)==before
            await apply(adapter,version=2,revision=1,key='next')
            aligned = await reconciler.reconcile('sim-dev')
            assert aligned.status=='ALIGNED' and aligned.runtime_revision==2
            assert len({r.reconciliation_id for r in (first,stale,aligned)})==3
        finally: await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('change',['head_content','runtime_json','invalid_json'])
def test_content_mismatch_no_overwrite_or_sensitive_snapshot(tmp_path,change):
    async def run():
        db,repo,_,_,_ = await ready(tmp_path)
        try:
            async with db.engine.begin() as conn:
                if change=='head_content': await conn.execute(text('UPDATE inventory_rollout_config SET percentage=50 WHERE version=1'))
                elif change=='invalid_json': await conn.execute(text('UPDATE inventory_deployment_runtime SET applied_config=:v'),{'v':'sensitive-sentinel-non-json'})
                else:
                    await conn.execute(text('UPDATE inventory_deployment_runtime SET applied_config=:v'),{'v':'{"user_query":"sensitive-sentinel-user-query"}'})
            before = await source_rows(db)
            result = await RuntimeReconciler(repo).reconcile('sim-dev')
            assert result.status=='CONTENT_MISMATCH'
            assert await source_rows(db)==before
            assert 'sensitive-sentinel' not in result.model_dump_json()
            assert set(result.details_snapshot.model_dump())=={'environment','config_version','runtime_version','runtime_revision','apply_version','apply_revision','mismatch_types'}
        finally: await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('change',['version','revision','environment','missing','not_latest','invalid_schema'])
def test_apply_evidence_mismatch_is_not_aligned(tmp_path,change):
    async def run():
        db,repo,_,adapter,receipt = await ready(tmp_path)
        try:
            if change=='not_latest':
                await enable(repo,50); await apply(adapter,version=2,revision=1,key='next')
                async with db.engine.begin() as conn:
                    # Runtime deliberately points back to an older but internally
                    # matching receipt. Latest success must still be checked.
                    old = (await repo.history())[1].model_dump_json()
                    await conn.execute(text('UPDATE inventory_deployment_runtime SET applied_version=1,runtime_revision=1,last_apply_id=:id,applied_config=:data'),{'id':receipt.apply_id,'data':old})
            elif change=='missing':
                # TEMPORARY DB corruption only; normal FK forbids this dangling ID.
                async with db.engine.begin() as conn:
                    await conn.execute(text('PRAGMA foreign_keys=OFF'))
                    await conn.execute(text("UPDATE inventory_deployment_runtime SET last_apply_id='missing'"))
                async with db.engine.connect() as conn: await conn.execute(text('PRAGMA foreign_keys=ON'))
            else:
                async with db.engine.begin() as conn:
                    if change=='version':
                        await conn.execute(text('UPDATE inventory_deployment_apply SET requested_version=0,after_version=0'))
                    elif change=='revision':
                        await conn.execute(text('UPDATE inventory_deployment_apply SET expected_runtime_revision=1,before_revision=1,after_revision=2'))
                    elif change=='environment':
                        await conn.execute(text("UPDATE inventory_deployment_apply SET environment='sim-other'"))
                    else:
                        await conn.execute(text('UPDATE inventory_deployment_apply SET actor=:v'),{'v':'invalid\nactor'})
            before = await source_rows(db)
            result = await RuntimeReconciler(repo).reconcile('sim-dev')
            assert result.status=='EVIDENCE_MISMATCH' and await source_rows(db)==before
            assert result.details_snapshot.mismatch_types==('EVIDENCE',)
        finally: await db.close()
    asyncio.run(run())


def test_runtime_ahead_is_drift_and_no_rollback(tmp_path):
    async def run():
        db,repo,_,adapter,_ = await ready(tmp_path)
        try:
            await enable(repo,50); await apply(adapter,version=2,revision=1,key='next')
            async with db.engine.begin() as conn:
                await conn.execute(text('PRAGMA foreign_keys=OFF'))
                await conn.execute(text('DELETE FROM inventory_rollout_config WHERE version=2'))
            async with db.engine.connect() as conn: await conn.execute(text('PRAGMA foreign_keys=ON'))
            before = await source_rows(db)
            result = await RuntimeReconciler(repo).reconcile('sim-dev')
            assert result.status=='DRIFT' and result.reason_code=='RECONCILIATION_RUNTIME_VERSION_AHEAD'
            assert await source_rows(db)==before
        finally: await db.close()
    asyncio.run(run())


def test_repeated_reconcile_deduplicates_result_and_audit(tmp_path):
    async def run():
        db,repo,_,_,_ = await ready(tmp_path)
        try:
            reconciler = RuntimeReconciler(repo)
            first = await reconciler.reconcile('sim-dev')
            for _ in range(10): assert await reconciler.reconcile('sim-dev')==first
            assert len(await reconciler.history('sim-dev'))==len(await reconciler.audit('sim-dev'))==1
        finally: await db.close()
    asyncio.run(run())


def test_revision_change_with_same_status_generates_new_observation(tmp_path):
    async def run():
        db,repo,_,_,_ = await ready(tmp_path)
        try:
            reconciler = RuntimeReconciler(repo)
            async with db.engine.begin() as conn:
                await conn.execute(text('UPDATE inventory_deployment_runtime SET runtime_revision=2'))
            first = await reconciler.reconcile('sim-dev')
            async with db.engine.begin() as conn:
                await conn.execute(text('UPDATE inventory_deployment_runtime SET runtime_revision=3'))
            second = await reconciler.reconcile('sim-dev')
            assert first.status==second.status=='EVIDENCE_MISMATCH'
            assert first.reconciliation_id!=second.reconciliation_id and len(await reconciler.history('sim-dev'))==2
        finally: await db.close()
    asyncio.run(run())


def test_independent_engines_concurrent_reconcile_returns_one_audited_result(tmp_path):
    from services.database import DatabaseService
    from services.inventory_rollout_repository import InventoryRolloutRepository
    async def run():
        db,repo,_,_,_ = await ready(tmp_path)
        other = DatabaseService('sqlite+aiosqlite:///' + str(tmp_path/'control.db'))
        try:
            first,second = RuntimeReconciler(repo),RuntimeReconciler(InventoryRolloutRepository(other))
            results = await asyncio.gather(first.reconcile('sim-dev'),second.reconcile('sim-dev'))
            assert results[0]==results[1]
            assert len(await second.history('sim-dev'))==len(await second.audit('sim-dev'))==1
        finally: await other.close(); await db.close()
    asyncio.run(run())


def test_audit_failure_rolls_back_result_and_no_source_changes(tmp_path):
    async def run():
        db,repo,_,_,_ = await ready(tmp_path)
        try:
            async with db.engine.begin() as conn:
                await conn.execute(text("CREATE TRIGGER reject_reconciliation_audit BEFORE INSERT ON inventory_runtime_reconciliation_audit BEGIN SELECT RAISE(ABORT,'synthetic'); END"))
            before = await source_rows(db); reconciler = RuntimeReconciler(repo)
            with pytest.raises(IntegrityError): await reconciler.reconcile('sim-dev')
            assert await reconciler.history('sim-dev')==() and await reconciler.audit('sim-dev')==()
            assert await source_rows(db)==before
        finally: await db.close()
    asyncio.run(run())


def test_database_and_program_exceptions_do_not_fabricate_aligned(tmp_path):
    async def run():
        db,repo,_,_,_ = await ready(tmp_path)
        def broken(): raise RuntimeError('synthetic-program-error')
        try:
            before = await source_rows(db)
            with pytest.raises(RuntimeError,match='synthetic-program-error'):
                await RuntimeReconciler(repo,clock=broken).reconcile('sim-dev')
            assert await source_rows(db)==before
            async with db.engine.begin() as conn: await conn.execute(text('DROP TABLE inventory_runtime_reconciliation_audit'))
            with pytest.raises(OperationalError): await RuntimeReconciler(repo).reconcile('sim-dev')
            assert await RuntimeReconciler(repo).history('sim-dev')==()
        finally: await db.close()
    asyncio.run(run())


def test_environment_isolation_and_bounded_history(tmp_path):
    async def run():
        db,repo,_,_,_ = await ready(tmp_path)
        try:
            reconciler = RuntimeReconciler(repo)
            first = await reconciler.reconcile('sim-dev')
            missing = await reconciler.reconcile('sim-other')
            assert first.status=='ALIGNED' and missing.status=='MISSING_RUNTIME'
            assert await reconciler.history('sim-dev')==(first,)
            assert len(await reconciler.audit('sim-other'))==1
            for value in (0,1001,True,'100'):
                with pytest.raises(ValueError): await reconciler.audit('sim-dev',limit=value)
        finally: await db.close()
    asyncio.run(run())


def test_details_schema_rejects_sensitive_or_unknown_fields():
    with pytest.raises(ValidationError):
        ReconciliationDetails(environment='sim-dev',user_query='sensitive-sentinel')


def test_fake_redis_observation_to_runtime_reconciliation_chain(tmp_path):
    from agents.inventory_agent import InventoryAgent
    from services.inventory_query_service import InventoryPolicyQueryService
    from services.inventory_read_policy import InventoryReadPolicyService
    from services.redis_inventory_v2 import RedisInventoryV2Service
    from services.inventory_rollout_approval import InventoryRolloutApprovalService
    from services.inventory_rollout_guard import InventoryRolloutGuard
    from services.inventory_rollout_executor import InventoryRolloutExecutor
    from models.inventory_rollout_guard_schema import GuardThresholds
    from tests.test_inventory_rollout_control_plane import plane
    from tests.test_inventory_rollout_service import PRODUCTS
    from tests.test_inventory_rollout_executor import approved
    from tests.test_inventory_outbox_repository import setup as inventory_setup
    from tests.test_inventory_redis_v2_protocol import FakeRedis
    async def run():
        db,repo,metrics = await setup(tmp_path); inventory = await inventory_setup(tmp_path)
        try:
            await enable(repo,100)
            agent = InventoryAgent(inventory_query_service=InventoryPolicyQueryService(
                InventoryReadPolicyService(inventory,RedisInventoryV2Service(FakeRedis()))))
            await plane(repo,metrics,agent,agent).run(PRODUCTS,sample_key='synthetic')
            approval = await approved(InventoryRolloutApprovalService(repo,InventoryRolloutGuard(metrics,
                thresholds=GuardThresholds(min_shadow_requests=1,min_comparisons=1))))
            execution = await InventoryRolloutExecutor(repo).execute(approval.approval_id,percentage=25,actor='synthetic')
            reconciler = RuntimeReconciler(repo)
            assert (await reconciler.reconcile('sim-dev')).status=='MISSING_RUNTIME'
            adapter = InventoryDeploymentAdapter(repo)
            await apply(adapter,version=execution.target_version)
            result = await reconciler.reconcile('sim-dev')
            assert result.status=='ALIGNED' and result.runtime_version==2
            assert (await inventory.get_inventory('P001')).stock==10
        finally: await inventory.close(); await db.close()
    asyncio.run(run())


def test_existing_result_cannot_be_silently_reused_with_corrupt_audit(tmp_path):
    async def run():
        db,repo,_,_,_ = await ready(tmp_path)
        try:
            reconciler = RuntimeReconciler(repo)
            await reconciler.reconcile('sim-dev')
            async with db.engine.begin() as conn:
                await conn.execute(text("DELETE FROM inventory_runtime_reconciliation_audit"))
            before = await source_rows(db)
            with pytest.raises(ValueError,match='AUDIT_INCONSISTENT'):
                await reconciler.reconcile('sim-dev')
            assert await source_rows(db)==before
            assert await reconciler.audit('sim-dev')==()
        finally: await db.close()
    asyncio.run(run())


def test_source_reads_share_one_snapshot_during_concurrent_update(tmp_path):
    from sqlalchemy.ext.asyncio import AsyncSession,async_sessionmaker
    from services.database import DatabaseService
    from services.inventory_rollout_repository import InventoryRolloutRepository
    async def run():
        db,repo,_,_,_ = await ready(tmp_path)
        other = DatabaseService('sqlite+aiosqlite:///' + str(tmp_path/'control.db'))
        entered,resume = asyncio.Event(),asyncio.Event()
        class PausingSession(AsyncSession):
            paused = False
            async def execute(self,statement,*args,**kwargs):
                result = await super().execute(statement,*args,**kwargs)
                if not PausingSession.paused and 'FROM inventory_rollout_config' in str(statement):
                    PausingSession.paused = True
                    entered.set()
                    await asyncio.wait_for(resume.wait(),5)
                return result
        task = None
        try:
            # WAL only on the TEMPORARY DB lets the writer commit while the
            # reader deliberately pauses after its initial config SELECT.
            async with db.engine.connect() as conn:
                assert (await conn.execute(text('PRAGMA journal_mode=WAL'))).scalar_one()=='wal'
            db.session_factory = async_sessionmaker(db.engine,class_=PausingSession,expire_on_commit=False)
            reconciler = RuntimeReconciler(repo)
            task = asyncio.create_task(reconciler.reconcile('sim-dev'))
            await asyncio.wait_for(entered.wait(),5)
            writer = InventoryRolloutRepository(other)
            await enable(writer,50)
            await apply(InventoryDeploymentAdapter(writer),version=2,revision=1,key='concurrent-update')
            resume.set()
            old = await asyncio.wait_for(task,5)
            assert old.status=='ALIGNED' and (old.config_version,old.runtime_version)==(1,1)
            current = await reconciler.reconcile('sim-dev')
            assert current.status=='ALIGNED' and (current.config_version,current.runtime_version)==(2,2)
            assert old.reconciliation_id!=current.reconciliation_id
        finally:
            resume.set()
            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task,return_exceptions=True)
            await other.close(); await db.close()
    asyncio.run(run())
