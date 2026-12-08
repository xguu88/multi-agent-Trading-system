"""Isolated Stage 4.5 reads: temporary SQLite and Fake Redis only."""
import asyncio
import pytest
from sqlalchemy.exc import OperationalError

from services.inventory_read_policy import InventoryReadPolicyService
from services.redis_inventory_v2 import RedisInventoryV2Service
from tests.test_inventory_outbox_repository import setup
from tests.test_inventory_redis_v2_protocol import FakeRedis
from tests.test_inventory_snapshot_rebuild import authority


@pytest.mark.parametrize('cached,status,source,stock', [
    ((9, 2), 'READY', 'REDIS_V2', 9),
    (None, 'SQL_ONLY', 'SQLITE', 9),
    ((10, 1), 'STALE', 'SQLITE', 9),
    ((8, 3), 'READY', 'REDIS_V2', 8),
    ((8, 2), 'CACHE_UNAVAILABLE', 'SQLITE', 9),
    ((0, 3), 'READY', 'REDIS_V2', 0),
])
def test_read_version_rules(tmp_path, cached, status, source, stock):
    async def run():
        db = await setup(tmp_path)
        try:
            await authority(db, 9, 2)
            fake = FakeRedis(); fake.values['inventory:P001'] = 'v1-sentinel'
            service = RedisInventoryV2Service(fake)
            if cached: await service.update_inventory_v2('P001', *cached)
            before = fake.values.copy()
            result = await InventoryReadPolicyService(db, service).get_stock('P001', cache_ready=True)
            assert (result.status, result.source, result.stock) == (status, source, stock)
            assert result.sqlite_version == 2
            assert result.authoritative_confirmed == (source == 'SQLITE')
            assert result.cache_ahead == (cached is not None and cached[1] > 2)
            assert result.model_dump_json()
            assert fake.values == before
            assert (await db.get_inventory('P001')).stock == 9
        finally:
            await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('ready,rebuilding,status', [
    (False, False, 'SQL_ONLY'), (True, True, 'REBUILDING'), (False, True, 'REBUILDING'),
])
def test_not_ready_or_rebuilding_bypasses_cache(tmp_path, ready, rebuilding, status):
    async def run():
        db = await setup(tmp_path)
        try:
            fake = FakeRedis(); fake.fail = RuntimeError('must not call')
            policy = InventoryReadPolicyService(db, RedisInventoryV2Service(fake))
            result = await policy.get_stock('P001', cache_ready=ready, rebuilding=rebuilding)
            assert (result.status, result.source, result.stock) == (status, 'SQLITE', 10)
            assert fake.calls == [] and result.authoritative_confirmed
        finally:
            await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('corrupt', [False, True])
def test_cache_failure_falls_back(tmp_path, corrupt):
    async def run():
        db = await setup(tmp_path)
        try:
            fake = FakeRedis()
            if corrupt: fake.values['inventory:v2:P001'] = 'bad-json'
            else: fake.fail = TimeoutError('synthetic')
            result = await InventoryReadPolicyService(db, RedisInventoryV2Service(fake)).get_stock('P001', cache_ready=True)
            assert (result.status, result.stock, result.source) == ('CACHE_UNAVAILABLE', 10, 'SQLITE')
            assert result.degraded and result.error_code == 'CACHE_UNAVAILABLE'
        finally:
            await db.close()
    asyncio.run(run())


def test_missing_authority_is_unknown_not_cached_positive_stock(tmp_path):
    async def run():
        db = await setup(tmp_path)
        try:
            fake = FakeRedis(); service = RedisInventoryV2Service(fake)
            await service.update_inventory_v2('MISSING', 100, 10)
            fake.calls.clear()
            result = await InventoryReadPolicyService(db, service).get_stock('MISSING', cache_ready=True)
            assert result.stock is None and result.sqlite_version is None
            assert not result.authoritative_confirmed
            assert result.error_code == 'INVENTORY_AUTHORITY_NOT_FOUND'
            assert fake.calls == []
        finally:
            await db.close()
    asyncio.run(run())


def test_authority_failure_propagates_without_cache_read(tmp_path, monkeypatch):
    async def run():
        db = await setup(tmp_path)
        try:
            fake = FakeRedis()
            async def broken(*args): raise OperationalError('synthetic', {}, RuntimeError())
            monkeypatch.setattr(db, 'get_inventory', broken)
            with pytest.raises(OperationalError):
                await InventoryReadPolicyService(db, RedisInventoryV2Service(fake)).get_stock('P001', cache_ready=True)
            assert fake.calls == []
        finally:
            await db.close()
    asyncio.run(run())


def test_unknown_cache_program_error_is_not_swallowed(tmp_path):
    async def run():
        db = await setup(tmp_path)
        try:
            fake = FakeRedis(); fake.fail = RuntimeError('synthetic bug')
            with pytest.raises(RuntimeError):
                await InventoryReadPolicyService(db, RedisInventoryV2Service(fake)).get_stock('P001', cache_ready=True)
        finally:
            await db.close()
    asyncio.run(run())


def test_flags_are_not_truthy_strings(tmp_path):
    async def run():
        db = await setup(tmp_path)
        try:
            fake = FakeRedis()
            with pytest.raises(ValueError, match='READ_POLICY_INVALID_FLAGS'):
                await InventoryReadPolicyService(db, RedisInventoryV2Service(fake)).get_stock('P001', cache_ready='false')
            assert fake.calls == []
        finally:
            await db.close()
    asyncio.run(run())


def test_policy_timeout_falls_back_to_sql(tmp_path):
    async def run():
        db = await setup(tmp_path)
        try:
            class HangingService:
                async def get_inventory_v2(self, product_id):
                    await asyncio.Event().wait()
            result = await InventoryReadPolicyService(db, HangingService(), cache_timeout_ms=1).get_stock('P001', cache_ready=True)
            assert result.status == 'CACHE_UNAVAILABLE' and result.source == 'SQLITE'
            assert result.stock == 10 and result.authoritative_confirmed
        finally:
            await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('override', [
    {'source': 'REDIS_V2', 'status': 'READY'},
    {'stock': True},
    {'status': 'READY'},
    {'authoritative_confirmed': False},
])
def test_result_schema_rejects_invalid_provenance_or_type(override):
    from pydantic import ValidationError
    from models.inventory_read_schemas import InventoryReadResult, InventoryReadStatus
    payload = dict(product_id='P001', stock=10, status=InventoryReadStatus.SQL_ONLY,
                   source='SQLITE', sqlite_version=1, authoritative_confirmed=True)
    payload.update(override)
    if isinstance(payload['status'], str):
        payload['status'] = InventoryReadStatus(payload['status'])
    with pytest.raises(ValidationError): InventoryReadResult.model_validate(payload)
