"""Stage 4.4: temporary SQLite and atomic behavioral Redis model only."""
import asyncio
import json
import pytest
from sqlalchemy import text

from services.database import DatabaseService
from services.inventory_snapshot_rebuild import InventorySnapshotRebuildService
from services.inventory_outbox_repository import InventoryOutboxRepository
from services.inventory_outbox_worker import InventoryOutboxWorker
from services.redis_inventory_v2 import RedisInventoryV2Service
from tests.test_inventory_outbox_repository import setup
from tests.test_inventory_redis_v2_protocol import FakeRedis


async def authority(db, stock, version):
    async with db.engine.begin() as connection:
        await connection.execute(text('UPDATE inventory SET stock=:s,version=:v WHERE product_id=:p'),
                                 {'s': stock, 'v': version, 'p': 'P001'})


@pytest.mark.parametrize('cached,expected', [
    (None, 'applied'), ((10, 1), 'applied'), ((9, 2), 'duplicate'),
    ((8, 3), 'stale_rejected'), ((8, 2), 'version_conflict'),
])
def test_rebuild_version_rules_and_no_fact_or_outbox_writes(tmp_path, cached, expected):
    async def run():
        db = await setup(tmp_path)
        try:
            await authority(db, 9, 2)
            fake = FakeRedis(); fake.values['inventory:P001'] = 'v1-sentinel'
            service = RedisInventoryV2Service(fake)
            if cached:
                await service.update_inventory_v2('P001', *cached)
            result = await InventorySnapshotRebuildService(db, service).rebuild()
            assert result.scanned == 1 and getattr(result, expected) == 1
            record = await service.get_inventory_v2('P001')
            assert (record.stock, record.version) == (cached if expected in ('stale_rejected', 'version_conflict') else (9, 2))
            assert result.fully_applied == (expected in ('applied', 'duplicate'))
            inventory = await db.get_inventory('P001')
            assert (inventory.stock, inventory.version) == (9, 2)
            async with db.engine.connect() as c:
                assert await c.scalar(text('SELECT COUNT(*) FROM inventory_outbox')) == 0
            assert fake.values['inventory:P001'] == 'v1-sentinel'
            assert all(key == 'inventory:v2:P001' for _, key in fake.calls)
        finally:
            await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('outbox_first', [True, False])
def test_rebuild_outbox_ordering(tmp_path, outbox_first):
    async def run():
        db = await setup(tmp_path)
        try:
            await authority(db, 9, 1)
            entered, release = asyncio.Event(), asyncio.Event()
            class BlockedRedis(FakeRedis):
                async def eval(self, script, count, key, raw):
                    if outbox_first and json.loads(raw)['version'] == 1:
                        entered.set(); await release.wait()
                    return await super().eval(script, count, key, raw)
            fake = BlockedRedis(); service = RedisInventoryV2Service(fake)
            rebuild = InventorySnapshotRebuildService(db, service)
            if outbox_first:
                task = asyncio.create_task(rebuild.rebuild())
                await asyncio.wait_for(entered.wait(), 5)
            else:
                assert (await rebuild.rebuild()).applied == 1
            # Only fixture changes authority; Rebuild/Worker never modify it.
            await authority(db, 8, 2)
            repo = InventoryOutboxRepository(db)
            await repo.create_event('P001', 8, 2, 'new-event')
            assert (await InventoryOutboxWorker(repo, service).run_once()).delivered == 1
            if outbox_first:
                release.set()
                assert (await asyncio.wait_for(task, 5)).stale_rejected == 1
            record = await service.get_inventory_v2('P001')
            assert (record.stock, record.version) == (8, 2)
        finally:
            await db.close()
    asyncio.run(run())


def test_simulated_cache_restart_and_recreated_database_reader(tmp_path):
    """Simulated key loss, NOT a real Redis or OS restart test."""
    async def run():
        db = await setup(tmp_path); fake = FakeRedis()
        url = str(db.engine.url)
        await authority(db, 1, 9)
        assert (await InventorySnapshotRebuildService(db, RedisInventoryV2Service(fake)).rebuild()).applied == 1
        await db.close()
        fake.values.clear()
        reopened = DatabaseService(url)
        try:
            service = RedisInventoryV2Service(fake)
            assert (await InventorySnapshotRebuildService(reopened, service).rebuild()).applied == 1
            record = await service.get_inventory_v2('P001')
            assert (record.stock, record.version) == (1, 9)
            assert await service.update_inventory_v2('P001', 9, 3) == 'STALE_REJECTED'
        finally:
            await reopened.close()
    asyncio.run(run())


def test_cache_unavailable_not_reported_as_rebuilt(tmp_path):
    async def run():
        db = await setup(tmp_path)
        try:
            fake = FakeRedis(); fake.fail = TimeoutError('synthetic')
            result = await InventorySnapshotRebuildService(db, RedisInventoryV2Service(fake)).rebuild()
            assert result.cache_unavailable == 1 and not result.fully_applied
            assert (await db.get_inventory('P001')).stock == 10
        finally:
            await db.close()
    asyncio.run(run())


def test_snapshot_validation_before_any_publication(tmp_path):
    from pydantic import ValidationError
    async def run():
        db = await setup(tmp_path)
        try:
            await authority(db, -1, 0)
            fake = FakeRedis()
            with pytest.raises(ValidationError):
                await InventorySnapshotRebuildService(db, RedisInventoryV2Service(fake)).rebuild()
            assert fake.calls == []
        finally:
            await db.close()
    asyncio.run(run())


def test_snapshot_limit_aborts_instead_of_partial_truncation(tmp_path):
    from models.database_models import InventoryModel, ProductModel
    async def run():
        db = await setup(tmp_path)
        try:
            async with db.session_factory() as session:
                session.add(ProductModel(product_id='P002', name='Synthetic', category='test', price=1))
                await session.flush()
                session.add(InventoryModel(product_id='P002', stock=0, version=0))
                await session.commit()
            fake = FakeRedis()
            with pytest.raises(ValueError, match='REBUILD_SNAPSHOT_LIMIT_EXCEEDED'):
                await InventorySnapshotRebuildService(db, RedisInventoryV2Service(fake), max_snapshot_items=1).rebuild()
            assert fake.calls == []
        finally:
            await db.close()
    asyncio.run(run())


def test_repeat_rebuild_is_idempotent(tmp_path):
    async def run():
        db = await setup(tmp_path)
        try:
            fake = FakeRedis(); service = RedisInventoryV2Service(fake)
            rebuild = InventorySnapshotRebuildService(db, service)
            assert (await rebuild.rebuild()).applied == 1
            initial = fake.values.copy()
            assert (await rebuild.rebuild()).duplicate == 1
            assert fake.values == initial
        finally:
            await db.close()
    asyncio.run(run())


def test_program_error_is_not_reported_as_cache_unavailable(tmp_path):
    async def run():
        db = await setup(tmp_path)
        try:
            class BrokenService:
                async def update_inventory_v2(self, *args): raise RuntimeError('synthetic bug')
            with pytest.raises(RuntimeError):
                await InventorySnapshotRebuildService(db, BrokenService()).rebuild()
        finally:
            await db.close()
    asyncio.run(run())
