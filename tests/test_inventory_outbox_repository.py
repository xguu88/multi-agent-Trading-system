"""All DDL below is explicit fresh temporary fixture setup, never migration."""
import asyncio
import pytest
from sqlalchemy import event, select, text
from sqlalchemy.exc import IntegrityError
from models.database_models import Base
from models.inventory_outbox_stage41 import InventoryOutboxEvent as Event
from models.schemas import Product
from services.database import DatabaseService
from services.inventory_outbox_repository import InventoryOutboxRepository as Repo, OutboxSchemaError, OutboxConflictError


async def setup(path):
    db=DatabaseService('sqlite+aiosqlite:///'+(path/'stage41.db').as_posix())
    await db.create_tables()
    await db.seed_products([Product(product_id='P001',name='Synthetic',category='test',price=1,stock=10)],allow_demo_seed=True)
    async with db.engine.begin() as c:
        await c.run_sync(lambda conn:Event.__table__.create(conn))
    return db


async def row(db,eid):
    async with db.session_factory() as s:return await s.get(Event,eid)


def test_create_replay_conflict_and_not_production_metadata(tmp_path):
    async def run():
        db=await setup(tmp_path)
        try:
            repo=Repo(db,clock_ms=lambda:1000)
            a=await repo.create_event('P001',9,1,'e1')
            assert a.status=='PENDING'
            assert (await repo.create_event('P001',9,1,'other')).event_id=='e1'
            with pytest.raises(OutboxConflictError):await repo.create_event('P001',8,1,'e1')
            assert Event.__table__ is not Base.metadata.tables['inventory_outbox']
        finally:await db.close()
    asyncio.run(run())


def test_delivery_requires_current_owner_and_is_terminal(tmp_path):
    async def run():
        db=await setup(tmp_path)
        try:
            repo=Repo(db,clock_ms=lambda:1000);await repo.create_event('P001',9,1,'e1')
            assert not await repo.mark_delivered('e1','wrong')
            claimed=(await repo.claim_batch())[0]
            assert claimed.status=='PROCESSING' and claimed.attempt_count==1
            assert not await repo.mark_delivered('e1','wrong')
            assert await repo.mark_delivered('e1',claimed.lease_token)
            assert not await repo.mark_failed('e1',claimed.lease_token,'ERROR')
            assert await repo.claim_batch()==[]
            final=await row(db,'e1')
            assert final.status=='DELIVERED' and final.delivered_at==1000 and final.lease_token is None
        finally:await db.close()
    asyncio.run(run())


def test_failed_retry_fields_and_max_attempts(tmp_path):
    async def run():
        db=await setup(tmp_path);now=[1000];repo=Repo(db,clock_ms=lambda:now[0],max_attempts=2)
        try:
            await repo.create_event('P001',9,1,'e1');a=(await repo.claim_batch())[0]
            assert await repo.mark_failed('e1',a.lease_token,'CACHE_UNAVAILABLE',retry_delay_ms=500)
            f=await row(db,'e1');assert (f.status,f.attempt_count,f.next_retry_at,f.last_error_code)==('FAILED',1,1500,'CACHE_UNAVAILABLE')
            assert await repo.claim_batch()==[]
            now[0]=1500;b=(await repo.claim_batch())[0]
            assert b.attempt_count==2 and b.lease_token!=a.lease_token
            assert not await repo.mark_delivered('e1',a.lease_token)
            assert await repo.mark_failed('e1',b.lease_token,'CACHE_UNAVAILABLE')
            assert (await row(db,'e1')).status=='DEAD' and await repo.claim_batch()==[]
        finally:await db.close()
    asyncio.run(run())


def test_recover_expired_processing_is_bounded_and_fences_old_token(tmp_path):
    async def run():
        db=await setup(tmp_path);now=[1000];repo=Repo(db,clock_ms=lambda:now[0])
        try:
            for i in range(3):await repo.create_event('P001',9-i,i,'e'+str(i))
            a=await repo.claim_batch(processing_timeout_ms=100)
            assert await repo.recover_stuck_processing()==0
            now[0]=1100
            assert not await repo.mark_delivered(a[0].event_id,a[0].lease_token)
            assert await repo.recover_stuck_processing(2)==2
            assert await repo.recover_stuck_processing()==1
            assert await repo.recover_stuck_processing()==0
            b=await repo.claim_batch()
            assert len(b)==3 and all(x.attempt_count==2 for x in b)
            assert not await repo.mark_delivered(a[0].event_id,a[0].lease_token)
        finally:await db.close()
    asyncio.run(run())


def test_two_independent_engines_claim_disjoint_batches(tmp_path):
    async def run():
        db=await setup(tmp_path);other=DatabaseService(str(db.engine.url))
        try:
            repo=Repo(db,clock_ms=lambda:1000);second=Repo(other,clock_ms=lambda:1000)
            for i in range(8):await repo.create_event('P001',i,i,'e'+str(i))
            a,b=await asyncio.gather(repo.claim_batch(4),second.claim_batch(4))
            assert len(a)==len(b)==4 and not {x.event_id for x in a}&{x.event_id for x in b}
            assert all(x.attempt_count==1 for x in a+b)
        finally:await other.close();await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('state',['UNKNOWN','PROCESSING','DELIVERED','FAILED','DEAD'])
def test_database_rejects_illegal_state_or_missing_required_transition_fields(tmp_path,state):
    async def run():
        db=await setup(tmp_path)
        try:
            repo=Repo(db);await repo.create_event('P001',9,1,'e1')
            with pytest.raises(IntegrityError):
                async with db.engine.begin() as c:await c.execute(text('UPDATE inventory_outbox SET status=:s'),{'s':state})
            assert (await row(db,'e1')).status=='PENDING'
        finally:await db.close()
    asyncio.run(run())


def test_stage1_schema_is_rejected_and_not_altered(tmp_path):
    async def run():
        db=DatabaseService('sqlite+aiosqlite:///'+(tmp_path/'old.db').as_posix())
        try:
            await db.create_tables(include_inventory_outbox=True)
            async with db.engine.connect() as c:before=await c.scalar(text("SELECT sql FROM sqlite_master WHERE name='inventory_outbox'"))
            with pytest.raises(OutboxSchemaError,match='INCOMPATIBLE'):await Repo(db).claim_batch()
            async with db.engine.connect() as c:assert await c.scalar(text("SELECT sql FROM sqlite_master WHERE name='inventory_outbox'"))==before
        finally:await db.close()
    asyncio.run(run())


def test_fk_and_unique_and_failed_create_roll_back(tmp_path):
    async def run():
        db=await setup(tmp_path);repo=Repo(db)
        try:
            with pytest.raises(IntegrityError):await repo.create_event('MISSING',1,0,'missing')
            await repo.create_event('P001',9,1,'e1')
            with pytest.raises(IntegrityError):
                async with db.engine.begin() as c:
                    await c.execute(text("INSERT INTO inventory_outbox(event_id,product_id,stock_version,stock,next_retry_at,created_at) VALUES ('e2','P001',1,9,0,0)"))
            assert (await row(db,'e1')).status=='PENDING' and await row(db,'missing') is None
        finally:await db.close()
    asyncio.run(run())


def test_recovery_exhausted_attempts_and_terminal_failure_are_dead(tmp_path):
    async def run():
        db=await setup(tmp_path);now=[1000];repo=Repo(db,clock_ms=lambda:now[0],max_attempts=1)
        try:
            await repo.create_event('P001',9,1,'e1');await repo.claim_batch(processing_timeout_ms=100)
            now[0]=1100
            assert await repo.recover_stuck_processing()==1
            assert (await row(db,'e1')).status=='DEAD'
            await repo.create_event('P001',8,2,'e2');a=(await repo.claim_batch())[0]
            assert await repo.mark_failed('e2',a.lease_token,'INVALID_PAYLOAD',terminal=True)
            assert (await row(db,'e2')).status=='DEAD'
            assert await repo.claim_batch()==[]
        finally:await db.close()
    asyncio.run(run())


def test_waiting_for_writer_lock_does_not_ack_with_stale_timestamp(tmp_path):
    async def run():
        db=await setup(tmp_path);other=DatabaseService(str(db.engine.url));now=[1000]
        try:
            repo=Repo(db,clock_ms=lambda:now[0]);second=Repo(other,clock_ms=lambda:now[0])
            await repo.create_event('P001',9,1,'e1');a=(await repo.claim_batch(processing_timeout_ms=100))[0]
            attempted=asyncio.Event()
            def before(c,cursor,statement,params,context,many):
                if statement=='BEGIN IMMEDIATE':attempted.set()
            event.listen(other.engine.sync_engine,'before_cursor_execute',before)
            async with db.engine.connect() as c:
                await c.execute(text('BEGIN IMMEDIATE'))
                task=asyncio.create_task(second.mark_delivered('e1',a.lease_token))
                await asyncio.wait_for(attempted.wait(),5)
                now[0]=1100
                await c.rollback()
            assert not await asyncio.wait_for(task,5)
            assert await repo.recover_stuck_processing()==1
        finally:await other.close();await db.close()
    asyncio.run(run())
