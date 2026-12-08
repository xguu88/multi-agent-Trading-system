"""Explicit Agent injection only; no production API or real services."""
import asyncio
import pytest
from sqlalchemy import text

from agents.inventory_agent import InventoryAgent
from models.schemas import Product
from models.inventory_batch_read_schemas import InventoryCacheReadiness
from services.inventory_query_service import InventoryPolicyQueryService
from services.inventory_read_policy import InventoryReadPolicyService
from services.redis_inventory_v2 import RedisInventoryV2Service
from tests.test_inventory_outbox_repository import setup
from tests.test_inventory_snapshot_rebuild import authority
from tests.test_inventory_redis_v2_protocol import FakeRedis


def product(pid='P001', stock=500):
    return Product(product_id=pid, name='Synthetic', category='test', price=1, stock=stock)


@pytest.mark.parametrize('kind,status,stock,state', [
    ('ready', 'READY', 8, 'degraded_in_stock'),
    ('missing', 'SQL_ONLY', 9, 'confirmed_in_stock'),
    ('stale', 'STALE', 9, 'confirmed_in_stock'),
    ('error', 'CACHE_UNAVAILABLE', 9, 'confirmed_in_stock'),
    ('rebuilding', 'REBUILDING', 9, 'confirmed_in_stock'),
])
def test_agent_explicit_injection(tmp_path, monkeypatch, kind, status, stock, state):
    async def run():
        db = await setup(tmp_path)
        try:
            await authority(db, 9, 2)
            fake = FakeRedis(); service = RedisInventoryV2Service(fake)
            if kind == 'ready': await service.update_inventory_v2('P001', 8, 3)
            elif kind == 'stale': await service.update_inventory_v2('P001', 10, 1)
            elif kind == 'error': fake.fail = TimeoutError('synthetic')
            adapter = InventoryPolicyQueryService(InventoryReadPolicyService(db, service),
                readiness_provider=lambda: InventoryCacheReadiness(cache_ready=True, rebuilding=kind == 'rebuilding'))
            def forbidden(*args, **kwargs): raise AssertionError('legacy dependency must not initialize')
            monkeypatch.setattr('agents.inventory_agent.RedisInventoryService', forbidden)
            monkeypatch.setattr('agents.inventory_agent.get_shared_mcp_client', forbidden)
            result = await InventoryAgent(inventory_query_service=adapter).run(products=[product()])
            assert result.success and result.available_products == ['P001']
            assert result.stock_states['P001'].stock == stock
            assert result.stock_states['P001'].status == state
            details = result.data['inventory_read_details']['items'][0]
            assert details['status'] == status and details['available']
            assert result.degraded
            assert (await db.get_inventory('P001')).stock == 9
        finally: await db.close()
    asyncio.run(run())


def test_batch_multiple_unique_ordered_ids_and_unknown_not_available(tmp_path):
    async def run():
        db = await setup(tmp_path)
        try:
            fake = FakeRedis(); adapter = InventoryPolicyQueryService(
                InventoryReadPolicyService(db, RedisInventoryV2Service(fake)))
            batch = await adapter.get_batch_read(['P001', 'MISSING', 'P001'])
            assert [x.product_id for x in batch.items] == ['P001', 'MISSING']
            assert batch.stocks == {'P001': 10, 'MISSING': None}
            assert batch.items[0].available and not batch.items[1].available
            assert batch.items[0].source == 'SQLITE'
            assert batch.items[1].error_code == 'INVENTORY_AUTHORITY_NOT_FOUND'
            result = await InventoryAgent(inventory_query_service=adapter).run(
                products=[product(), product('MISSING', 999)])
            assert result.success and result.available_products == ['P001']
            assert result.stock_states['MISSING'].status == 'unknown'
            assert result.stock_states['MISSING'].stock is None
            assert fake.calls == []
        finally: await db.close()
    asyncio.run(run())


def test_zero_inventory_not_resurrected_by_product_snapshot(tmp_path):
    async def run():
        db = await setup(tmp_path)
        try:
            await authority(db, 0, 2)
            adapter = InventoryPolicyQueryService(InventoryReadPolicyService(db, RedisInventoryV2Service(FakeRedis())))
            result = await InventoryAgent(inventory_query_service=adapter).run(products=[product(stock=500)])
            assert result.success and not result.available_products
            assert result.stock_states['P001'].status == 'out_of_stock'
        finally: await db.close()
    asyncio.run(run())


def test_readiness_is_taken_once_per_batch(tmp_path):
    async def run():
        db = await setup(tmp_path)
        try:
            calls = []
            def provider():
                calls.append(1); return InventoryCacheReadiness(cache_ready=False)
            adapter = InventoryPolicyQueryService(InventoryReadPolicyService(db, RedisInventoryV2Service(FakeRedis())), readiness_provider=provider)
            batch = await adapter.get_batch_read(['P001', 'MISSING'])
            assert len(batch.items) == 2 and calls == [1]
            assert (await adapter.get_batch_read([])).items == () and calls == [1]
        finally: await db.close()
    asyncio.run(run())


def test_input_limits_and_single_unknown_do_not_return_snapshot_stock(tmp_path):
    from pydantic import ValidationError
    async def run():
        db = await setup(tmp_path)
        try:
            adapter = InventoryPolicyQueryService(InventoryReadPolicyService(db, RedisInventoryV2Service(FakeRedis())))
            with pytest.raises(ValidationError): await adapter.get_batch_read(['P001'] * 101)
            with pytest.raises(ValidationError): await adapter.get_batch_read([123])
            agent = InventoryAgent(inventory_query_service=adapter)
            assert await agent._check_stock('MISSING', 999) is None
        finally: await db.close()
    asyncio.run(run())


def test_read_adapter_cannot_invoke_order_or_change_business_data(tmp_path, monkeypatch):
    async def run():
        db = await setup(tmp_path)
        try:
            async def forbidden(*args, **kwargs): raise AssertionError('order call forbidden')
            monkeypatch.setattr('services.order_service.OrderService.create_order', forbidden)
            async def snapshot():
                async with db.engine.connect() as c:
                    return tuple([await c.scalar(text(sql)) for sql in (
                        'SELECT stock FROM inventory', 'SELECT version FROM inventory',
                        'SELECT COUNT(*) FROM orders', 'SELECT COUNT(*) FROM order_idempotency',
                        'SELECT COUNT(*) FROM inventory_outbox')])
            before = await snapshot()
            adapter = InventoryPolicyQueryService(InventoryReadPolicyService(db, RedisInventoryV2Service(FakeRedis())))
            assert (await InventoryAgent(inventory_query_service=adapter).run(products=[product()])).success
            assert await snapshot() == before
        finally: await db.close()
    asyncio.run(run())


def test_batch_concurrency_bounded_and_order_preserved():
    from models.inventory_read_schemas import InventoryReadResult, InventoryReadStatus
    async def run():
        release, entered = asyncio.Event(), asyncio.Event()
        active = [0]; maximum = [0]
        class Policy:
            async def get_stock(self, pid, **kwargs):
                active[0] += 1; maximum[0] = max(maximum[0], active[0])
                if active[0] == 2: entered.set()
                try:
                    await release.wait()
                    return InventoryReadResult(product_id=pid, stock=1, source='SQLITE',
                        status=InventoryReadStatus.SQL_ONLY, sqlite_version=0, authoritative_confirmed=True)
                finally: active[0] -= 1
        adapter = InventoryPolicyQueryService(Policy(), max_concurrent=2)
        ids = ['P' + str(i) for i in range(6)]
        task = asyncio.create_task(adapter.get_batch_read(ids))
        await asyncio.wait_for(entered.wait(), 5)
        assert active[0] == 2
        release.set()
        result = await asyncio.wait_for(task, 5)
        assert maximum[0] == 2 and [x.product_id for x in result.items] == ids
    asyncio.run(run())


def test_failed_batch_cancels_sibling_instead_of_returning_partial_success():
    async def run():
        entered, cancelled = asyncio.Event(), asyncio.Event()
        class Policy:
            async def get_stock(self, pid, **kwargs):
                if pid == 'P001':
                    entered.set()
                    try: await asyncio.Event().wait()
                    finally: cancelled.set()
                await entered.wait()
                raise RuntimeError('synthetic bug')
        with pytest.raises(ExceptionGroup):
            await InventoryPolicyQueryService(Policy()).get_batch_read(['P001', 'P002'])
        assert cancelled.is_set()
    asyncio.run(run())
