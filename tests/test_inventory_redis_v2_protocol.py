"""Isolated protocol model. No Redis server or business data is used."""
import asyncio
import json
import random
import time
import pytest


class FakeRedis:
    """Atomic behavioral model of EVAL; NOT a Lua interpreter."""
    def __init__(self):
        self.values = {}
        self.calls = []
        self.lock = asyncio.Lock()
        self.fail = None
        self.ack_lost = False

    async def eval(self, script, key_count, key, raw):
        self.calls.append(('eval', key))
        assert key_count == 1 and "redis.call('GET'" in script and "redis.call('SET'" in script
        if self.fail: raise self.fail
        async with self.lock:
            incoming = json.loads(raw)
            current = self.values.get(key)
            if current is not None:
                from models.inventory_cache_schemas import InventoryCacheRecord
                try:
                    current = InventoryCacheRecord.model_validate_json(current)
                except ValueError: return 'CACHE_UNAVAILABLE'
                if current.product_id != incoming['product_id']: return 'CACHE_UNAVAILABLE'
                if incoming['version'] < current.version: return 'STALE_REJECTED'
                if incoming['version'] == current.version:
                    return 'DUPLICATE' if incoming['stock'] == current.stock else 'VERSION_CONFLICT'
            self.values[key] = raw
            if self.ack_lost:
                self.ack_lost = False
                raise TimeoutError('synthetic lost ACK')
            return 'APPLIED'

    async def get(self, key):
        self.calls.append(('get',key))
        if self.fail: raise self.fail
        return self.values.get(key)


def service(fake):
    from services.redis_inventory_v2 import RedisInventoryV2Service
    return RedisInventoryV2Service(fake, clock_ms=lambda:123456789)


def test_first_update_newer_stale_duplicate_and_conflict():
    async def run():
        fake=FakeRedis(); s=service(fake)
        assert await s.update_inventory_v2('P001',10,1)=='APPLIED'
        assert await s.update_inventory_v2('P001',8,2)=='APPLIED'
        stable=fake.values.copy()
        assert await s.update_inventory_v2('P001',10,1)=='STALE_REJECTED'
        assert await s.update_inventory_v2('P001',8,2)=='DUPLICATE'
        assert await s.update_inventory_v2('P001',7,2)=='VERSION_CONFLICT'
        assert fake.values==stable
        record=await s.get_inventory_v2('P001')
        assert (record.stock,record.version,record.updated_at)==(8,2,123456789)
        assert all(name=='eval' for name,_ in fake.calls[:-1])
    asyncio.run(run())


def test_two_clients_controlled_random_order_never_regresses():
    async def run():
        fake=FakeRedis();a=service(fake);b=service(fake)
        rng=random.Random(7)
        for _ in range(30):
            fake.values.clear()
            tasks=[a.update_inventory_v2('P001',6,6),b.update_inventory_v2('P001',7,7)]
            rng.shuffle(tasks)
            await asyncio.gather(*tasks)
            assert (await a.get_inventory_v2('P001')).version==7
    asyncio.run(run())


def test_legacy_keys_never_read_written_or_deleted():
    async def run():
        fake=FakeRedis();fake.values['inventory:P001']='999';s=service(fake)
        assert await s.get_inventory_v2('P001') is None
        assert await s.update_inventory_v2('P001',0,0)=='APPLIED'
        assert (await s.get_inventory_v2('P001')).stock==0
        assert fake.values['inventory:P001']=='999'
        assert all(key=='inventory:v2:P001' for _,key in fake.calls)
    asyncio.run(run())


@pytest.mark.parametrize('operation',['get','update'])
def test_timeout_is_unavailable_not_missing(operation):
    async def run():
        fake=FakeRedis();fake.fail=TimeoutError('synthetic timeout');s=service(fake)
        result=await s.get_inventory_v2('P001') if operation=='get' else await s.update_inventory_v2('P001',1,1)
        assert result=='CACHE_UNAVAILABLE'
    asyncio.run(run())


def test_applied_but_ack_lost_retry_is_duplicate():
    async def run():
        fake=FakeRedis();s=service(fake);fake.ack_lost=True
        assert await s.update_inventory_v2('P001',8,2)=='CACHE_UNAVAILABLE'
        assert await s.update_inventory_v2('P001',8,2)=='DUPLICATE'
        assert (await s.get_inventory_v2('P001')).stock==8
    asyncio.run(run())


@pytest.mark.parametrize('raw',['bad JSON','[]','{}','{"product_id":"P001","stock":-1,"version":0,"updated_at":0}','{"product_id":"OTHER","stock":1,"version":0,"updated_at":0}'])
def test_corrupt_cache_is_not_silently_repaired(raw):
    async def run():
        fake=FakeRedis();fake.values['inventory:v2:P001']=raw;s=service(fake)
        assert await s.get_inventory_v2('P001')=='CACHE_UNAVAILABLE'
        assert await s.update_inventory_v2('P001',1,1)=='CACHE_UNAVAILABLE'
        assert fake.values['inventory:v2:P001']==raw
    asyncio.run(run())


def test_thousand_fake_updates_latency(capsys):
    async def run():
        fake=FakeRedis();s=service(fake);samples=[]
        for version in range(1000):
            start=time.perf_counter()
            assert await s.update_inventory_v2('P001',1000-version,version)=='APPLIED'
            samples.append((time.perf_counter()-start)*1000)
        ordered=sorted(samples)
        p95=ordered[949]+(ordered[950]-ordered[949])*.05
        with capsys.disabled():print('V2_FAKE_PERFORMANCE count=1000 mean_ms=%.6f p95_ms=%.6f'%(sum(samples)/1000,p95))
    asyncio.run(run())


@pytest.mark.parametrize('field,value',[('stock',-1),('stock',1.5),('stock',True),('stock','1'),('version',-1),('version',1.5),('version',2**53),('stock',2**53),('product_id','bad key')])
def test_invalid_input_rejected_before_redis(field,value):
    from pydantic import ValidationError
    async def run():
        fake=FakeRedis();s=service(fake)
        args=dict(product_id='P001',stock=1,version=1);args[field]=value
        with pytest.raises(ValidationError):await s.update_inventory_v2(**args)
        assert fake.calls==[]
    asyncio.run(run())


@pytest.mark.parametrize('reply',[None,1,'UNRECOGNIZED',b'\xff'])
def test_invalid_eval_reply_is_unavailable(reply):
    class Invalid(FakeRedis):
        async def eval(self,*args):return reply
    async def run():
        assert await service(Invalid()).update_inventory_v2('P001',1,1)=='CACHE_UNAVAILABLE'
    asyncio.run(run())


def test_byte_response_and_exact_lua_safe_integer_boundary():
    from models.inventory_cache_schemas import MAX_CACHE_INTEGER
    class Bytes(FakeRedis):
        async def eval(self,*args):return (await super().eval(*args)).encode()
        async def get(self,*args):
            value=await super().get(*args)
            return value.encode() if value else None
    async def run():
        s=service(Bytes())
        assert await s.update_inventory_v2('P001',MAX_CACHE_INTEGER,MAX_CACHE_INTEGER)=='APPLIED'
        r=await s.get_inventory_v2('P001')
        assert r.stock==r.version==MAX_CACHE_INTEGER
    asyncio.run(run())


def test_unknown_programming_error_propagates():
    async def run():
        fake=FakeRedis();fake.fail=RuntimeError('synthetic bug');s=service(fake)
        with pytest.raises(RuntimeError):await s.update_inventory_v2('P001',1,1)
        with pytest.raises(RuntimeError):await s.get_inventory_v2('P001')
    asyncio.run(run())


def test_cache_reset_requires_future_authoritative_rebuild():
    async def run():
        fake=FakeRedis();s=service(fake)
        await s.update_inventory_v2('P001',5,5)
        fake.values.clear()  # Synthetic reset: version memory is gone.
        assert await s.update_inventory_v2('P001',9,3)=='APPLIED'
        assert (await s.get_inventory_v2('P001')).version==3
        # Stage 3 alone does not fence old events across a lost-cache epoch.
    asyncio.run(run())


def test_optional_actual_lua_with_in_memory_redis_stubs():
    lupa=pytest.importorskip('lupa',reason='Lua runtime not installed; real Redis prohibited')
    from services.redis_inventory_v2 import UPDATE_INVENTORY_V2_LUA
    lua=lupa.LuaRuntime(unpack_returned_tuples=True)
    values={}
    def table(value):
        if isinstance(value,dict):return lua.table_from({k:table(v) for k,v in value.items()})
        if isinstance(value,list):return lua.table_from([table(v) for v in value])
        return value
    def call(op,key,*args):
        if op=='GET':return values.get(key)
        if op=='SET':values[key]=args[0];return 'OK'
        raise AssertionError('unexpected Redis command')
    lua.globals().cjson=lua.table_from({'decode':lambda raw:table(json.loads(raw))})
    lua.globals().redis=lua.table_from({'call':call})
    def update(stock,version):
        lua.globals().KEYS=lua.table_from(['inventory:v2:P001'])
        lua.globals().ARGV=lua.table_from([json.dumps(dict(product_id='P001',stock=stock,version=version,updated_at=123))])
        return lua.execute(UPDATE_INVENTORY_V2_LUA)
    assert update(10,1)=='APPLIED'
    assert update(8,2)=='APPLIED'
    assert update(10,1)=='STALE_REJECTED'
    assert update(8,2)=='DUPLICATE'
    assert update(7,2)=='VERSION_CONFLICT'
