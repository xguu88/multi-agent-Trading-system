"""Stage 2 producer tests: temporary SQLite, no Redis/LLM/real orders."""
import asyncio
import pytest
from sqlalchemy import event, select, func
from sqlalchemy.exc import SQLAlchemyError
from models.database_models import InventoryModel
from models.inventory_outbox import InventoryOutboxModel
from models.order_models import OrderModel, OrderReceiptModel
from models.schemas import Product
from services.database import DatabaseService
from services.order_service import OrderService


class ForbiddenRedis:
    calls = 0
    async def sync_product_stock(self, *args):
        self.calls += 1
        raise ConnectionError('synthetic Redis offline')


async def setup(path, stock=10):
    db = DatabaseService('sqlite+aiosqlite:///' + (path / 'producer.db').as_posix())
    await db.create_tables(include_inventory_outbox=True)
    await db.seed_products([Product(product_id='P001', name='Synthetic', category='test', price=1, stock=stock)], allow_demo_seed=True)
    return db


def request(key='one', user='U001', **kwargs):
    return dict(user_id=user, product_id='P001', quantity=3, idempotency_key=key, **kwargs)


async def state(db):
    async with db.session_factory() as s:
        inv = await s.scalar(select(InventoryModel))
        return (inv.stock, inv.version, *[await s.scalar(select(func.count()).select_from(m))
                  for m in (OrderModel, OrderReceiptModel, InventoryOutboxModel)])


def test_success_is_atomic_and_redis_never_called(tmp_path):
    async def run():
        db = await setup(tmp_path); redis = ForbiddenRedis()
        try:
            result = await OrderService(db, redis).create_order(**request())
            assert result['status'] == 'SUCCESS'
            assert await state(db) == (7, 1, 1, 1, 1)
            async with db.session_factory() as s:
                out = await s.scalar(select(InventoryOutboxModel))
                assert (out.product_id,out.stock,out.stock_version,out.status,out.attempt_count) == ('P001',7,1,'PENDING',0)
                assert out.created_at == out.next_retry_at and out.lease_token is None
                receipt = await s.scalar(select(OrderReceiptModel))
                assert receipt.order_id == result['order_id'] and receipt.status == 'SUCCESS'
            assert redis.calls == 0
        finally: await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('checkpoint',['orders','inventory_outbox','commit'])
def test_failure_rolls_back_all_four_facts(tmp_path, checkpoint):
    async def run():
        db = await setup(tmp_path)
        try:
            service = OrderService(db, ForbiddenRedis())
            def fault(conn,cursor,sql,params,context,many):
                if sql.upper().startswith('INSERT INTO ' + checkpoint.upper()):
                    raise SQLAlchemyError('synthetic after INSERT failure')
            async def fail_commit(s): raise SQLAlchemyError('synthetic before commit')
            if checkpoint == 'commit': service._commit = fail_commit
            else: event.listen(db.engine.sync_engine,'after_cursor_execute',fault)
            assert (await service.create_order(**request()))['status'] == 'UNKNOWN'
            assert await state(db) == (10,0,0,0,0)
        finally: await db.close()
    asyncio.run(run())


def test_replay_and_conflict_do_not_create_another_event(tmp_path):
    async def run():
        db = await setup(tmp_path)
        try:
            service = OrderService(db, ForbiddenRedis())
            first = await service.create_order(**request())
            assert first['status'] == 'SUCCESS'
            assert await OrderService(db, ForbiddenRedis()).create_order(**request()) == first
            changed = request(); changed['product_id'] = 'OTHER'
            assert (await service.create_order(**changed))['error_code'] == 'IDEMPOTENCY_CONFLICT'
            assert await state(db) == (7,1,1,1,1)
        finally: await db.close()
    asyncio.run(run())


def test_two_users_last_item_single_commit(tmp_path):
    async def run():
        db = await setup(tmp_path,1); other = DatabaseService(str(db.engine.url))
        try:
            a=request();a['quantity']=1
            b=request('two','U002');b['quantity']=1
            results=await asyncio.gather(OrderService(db,ForbiddenRedis()).create_order(**a),OrderService(other,ForbiddenRedis()).create_order(**b))
            assert sorted(r['status'] for r in results) == ['FAILED','SUCCESS']
            assert await state(db) == (0,1,1,2,1)
        finally: await other.close();await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('kind',['missing','insufficient'])
def test_deterministic_rejection_has_receipt_but_no_version_or_event(tmp_path, kind):
    async def run():
        db = await setup(tmp_path)
        try:
            args = request()
            if kind == 'missing': args['product_id']='UNKNOWN'
            else: args['quantity']=11
            service=OrderService(db,ForbiddenRedis())
            result=await service.create_order(**args)
            assert result['status']=='FAILED'
            assert await service.create_order(**args)==result
            assert await state(db)==(10,0,0,1,0)
        finally:await db.close()
    asyncio.run(run())


def test_commit_ack_lost_recovery_replays_exact_outbox(tmp_path):
    async def run():
        db=await setup(tmp_path)
        try:
            service=OrderService(db,ForbiddenRedis()); commit=service._commit
            async def lost(s):
                await commit(s)
                raise SQLAlchemyError('synthetic commit acknowledgement loss')
            service._commit=lost
            assert (await service.create_order(**request()))['status']=='UNKNOWN'
            assert (await service.get_order_status('U001','one'))['status']=='SUCCESS'
            assert (await service.create_order(**request()))['status']=='SUCCESS'
            assert await state(db)==(7,1,1,1,1)
        finally:await db.close()
    asyncio.run(run())


def test_missing_outbox_refuses_without_ddl_or_deduction(tmp_path):
    async def run():
        db=await setup(tmp_path)
        try:
            async with db.engine.begin() as c:
                await c.run_sync(lambda conn:InventoryOutboxModel.__table__.drop(conn))
            result=await OrderService(db,ForbiddenRedis()).create_order(**request())
            assert result['status']=='NOT_EXECUTED' and result['error_code']=='ORDER_MIGRATION_REQUIRED'
            assert (await db.get_inventory('P001')).stock==10
        finally:await db.close()
    asyncio.run(run())


def test_unknown_program_error_is_not_swallowed_and_still_rolls_back(tmp_path):
    async def run():
        db=await setup(tmp_path)
        try:
            service=OrderService(db,ForbiddenRedis())
            async def fault(s):raise RuntimeError('synthetic programming bug')
            service._commit=fault
            with pytest.raises(RuntimeError,match='programming bug'):
                await service.create_order(**request())
            assert await state(db)==(10,0,0,0,0)
        finally:await db.close()
    asyncio.run(run())


def test_successive_orders_have_exact_monotonic_snapshots(tmp_path):
    async def run():
        db=await setup(tmp_path)
        try:
            service=OrderService(db,ForbiddenRedis())
            for key in ('one','two'):
                assert (await service.create_order(**request(key)))['status']=='SUCCESS'
            assert await state(db)==(4,2,2,2,2)
            async with db.session_factory() as s:
                events=(await s.execute(select(InventoryOutboxModel.stock_version,InventoryOutboxModel.stock).order_by(InventoryOutboxModel.stock_version))).all()
                assert events==[(1,7),(2,4)]
        finally:await db.close()
    asyncio.run(run())
