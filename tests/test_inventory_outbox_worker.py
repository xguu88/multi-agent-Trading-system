"""Temporary SQLite and behavioral Fake Redis only; no worker auto-start."""
import asyncio
import pytest
from services.inventory_outbox_repository import InventoryOutboxRepository
from services.inventory_outbox_worker import InventoryOutboxWorker
from services.redis_inventory_v2 import RedisInventoryV2Service
from tests.test_inventory_outbox_repository import setup, row
from tests.test_inventory_redis_v2_protocol import FakeRedis


@pytest.mark.parametrize('initial,expected', [
    (None, 'APPLIED'), ((1, 9), 'DUPLICATE'), ((2, 8), 'STALE_REJECTED'),
    ((1, 8), 'VERSION_CONFLICT'),
])
def test_delivery_mapping_and_inventory_fact_unchanged(tmp_path, initial, expected):
    async def run():
        db = await setup(tmp_path)
        try:
            now = [1000]
            repo = InventoryOutboxRepository(db, clock_ms=lambda: now[0])
            fake = FakeRedis()
            fake.values['inventory:P001'] = 'legacy-sentinel'
            service = RedisInventoryV2Service(fake, clock_ms=lambda: now[0])
            if initial:
                await service.update_inventory_v2('P001', initial[1], initial[0])
            await repo.create_event('P001', 9, 1, 'event1')
            result = await InventoryOutboxWorker(repo, service).run_once()
            event = await row(db, 'event1')
            assert result.claimed == 1
            if expected == 'VERSION_CONFLICT':
                assert event.status == 'FAILED' and result.failed == 1
                assert event.last_error_code == expected and event.next_retry_at == 2000
            else:
                assert event.status == 'DELIVERED' and result.delivered == 1
            assert event.stock_version == 1 and event.stock == 9
            assert fake.values['inventory:P001'] == 'legacy-sentinel'
            assert all(key == 'inventory:v2:P001' for _, key in fake.calls)
            assert (await db.get_inventory('P001')).stock == 10
        finally:
            await db.close()
    asyncio.run(run())


def test_redis_exception_failed_backoff_then_retry(tmp_path):
    async def run():
        db = await setup(tmp_path)
        try:
            now = [1000]
            repo = InventoryOutboxRepository(db, clock_ms=lambda: now[0])
            fake = FakeRedis(); fake.fail = TimeoutError('synthetic')
            service = RedisInventoryV2Service(fake, clock_ms=lambda: now[0])
            worker = InventoryOutboxWorker(repo, service, retry_delay_ms=500)
            await repo.create_event('P001', 9, 1, 'event1')
            assert (await worker.run_once()).failed == 1
            event = await row(db, 'event1')
            assert (event.status, event.last_error_code, event.next_retry_at) == ('FAILED', 'CACHE_UNAVAILABLE', 1500)
            assert (await worker.run_once()).claimed == 0
            fake.fail = None; now[0] = 1500
            assert (await worker.run_once()).delivered == 1
            assert (await row(db, 'event1')).attempt_count == 2
        finally:
            await db.close()
    asyncio.run(run())


def test_applied_but_ack_lost_replays_duplicate(tmp_path):
    async def run():
        db = await setup(tmp_path)
        try:
            now = [1000]; repo = InventoryOutboxRepository(db, clock_ms=lambda: now[0])
            fake = FakeRedis(); fake.ack_lost = True
            worker = InventoryOutboxWorker(repo, RedisInventoryV2Service(fake), retry_delay_ms=1)
            await repo.create_event('P001', 9, 1, 'event1')
            assert (await worker.run_once()).failed == 1
            first = fake.values.copy(); now[0] += 1
            assert (await worker.run_once()).delivered == 1
            assert fake.values == first
        finally:
            await db.close()
    asyncio.run(run())


def test_stale_owner_cannot_finish_reclaimed_event(tmp_path):
    async def run():
        db = await setup(tmp_path)
        try:
            now = [1000]; repo = InventoryOutboxRepository(db, clock_ms=lambda: now[0])
            entered, release = asyncio.Event(), asyncio.Event()
            fake = FakeRedis(); service = RedisInventoryV2Service(fake)
            class BlockedService:
                async def update_inventory_v2(self, *args):
                    entered.set(); await release.wait()
                    return await service.update_inventory_v2(*args)
            worker = InventoryOutboxWorker(repo, BlockedService(), processing_timeout_ms=100)
            await repo.create_event('P001', 9, 1, 'event1')
            task = asyncio.create_task(worker.run_once())
            await asyncio.wait_for(entered.wait(), 5)
            now[0] = 1100
            assert await repo.recover_stuck_processing() == 1
            new_owner = (await repo.claim_batch())[0]
            release.set()
            result = await asyncio.wait_for(task, 5)
            assert result.lease_lost == 1 and result.delivered == 0
            assert (await row(db, 'event1')).lease_token == new_owner.lease_token
            assert await repo.mark_delivered('event1', new_owner.lease_token)
        finally:
            await db.close()
    asyncio.run(run())


def test_interrupted_task_recovered_by_new_worker(tmp_path):
    """Task interruption, not an OS process-crash test."""
    async def run():
        db = await setup(tmp_path)
        try:
            now = [1000]; repo = InventoryOutboxRepository(db, clock_ms=lambda: now[0])
            entered = asyncio.Event(); fake = FakeRedis(); service = RedisInventoryV2Service(fake)
            class InterruptedService:
                async def update_inventory_v2(self, *args):
                    await service.update_inventory_v2(*args)
                    entered.set(); await asyncio.Event().wait()
            await repo.create_event('P001', 9, 1, 'event1')
            task = asyncio.create_task(InventoryOutboxWorker(repo, InterruptedService(), processing_timeout_ms=100).run_once())
            await asyncio.wait_for(entered.wait(), 5); task.cancel()
            with pytest.raises(asyncio.CancelledError): await task
            assert (await row(db, 'event1')).status == 'PROCESSING'
            assert (await InventoryOutboxWorker(repo, service).run_once()).claimed == 0
            now[0] = 1100
            result = await InventoryOutboxWorker(repo, service).run_once()
            assert result.recovered == result.delivered == 1
            assert (await row(db, 'event1')).attempt_count == 2
        finally:
            await db.close()
    asyncio.run(run())


def test_program_error_not_disguised_as_redis_failure(tmp_path):
    async def run():
        db = await setup(tmp_path)
        try:
            repo = InventoryOutboxRepository(db)
            class BrokenService:
                async def update_inventory_v2(self, *args): raise RuntimeError('synthetic bug')
            await repo.create_event('P001', 9, 1, 'event1')
            with pytest.raises(RuntimeError): await InventoryOutboxWorker(repo, BrokenService()).run_once()
            assert (await row(db, 'event1')).status == 'PROCESSING'
        finally:
            await db.close()
    asyncio.run(run())


def test_worker_timeout_and_attempt_exhaustion(tmp_path):
    async def run():
        db = await setup(tmp_path)
        try:
            repo = InventoryOutboxRepository(db, max_attempts=1)
            class HangingService:
                async def update_inventory_v2(self, *args):
                    await asyncio.Event().wait()
            await repo.create_event('P001', 9, 1, 'event1')
            result = await InventoryOutboxWorker(repo, HangingService(), delivery_timeout_ms=1).run_once()
            assert result.failed == 1
            event = await row(db, 'event1')
            assert event.status == 'DEAD' and event.last_error_code == 'CACHE_UNAVAILABLE'
        finally:
            await db.close()
    asyncio.run(run())


def test_unrecognized_result_does_not_mark_delivered(tmp_path):
    async def run():
        db = await setup(tmp_path)
        try:
            repo = InventoryOutboxRepository(db)
            class InvalidService:
                async def update_inventory_v2(self, *args): return 'UNRECOGNIZED'
            await repo.create_event('P001', 9, 1, 'event1')
            with pytest.raises(ValueError): await InventoryOutboxWorker(repo, InvalidService()).run_once()
            assert (await row(db, 'event1')).status == 'PROCESSING'
        finally:
            await db.close()
    asyncio.run(run())
