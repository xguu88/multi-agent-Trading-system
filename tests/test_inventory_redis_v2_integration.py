"""Opt-in real Redis 7 Lua tests. Own disposable Docker; never use REDIS_URL.

ECOM_RUN_REDIS_V2_INTEGRATION=1 enables these tests. Docker failure is a failure,
not a skip. Default offline suites skip the whole module.
"""
import asyncio
from collections import Counter
import json
import os
import random
import subprocess
import time
import uuid

import pytest
import redis
from redis.asyncio import Redis

from services.redis_inventory_v2 import RedisInventoryV2Service
from services.inventory_outbox_repository import InventoryOutboxRepository
from services.inventory_outbox_worker import InventoryOutboxWorker
from tests.test_inventory_outbox_repository import setup, row

pytestmark = pytest.mark.skipif(
    os.environ.get('ECOM_RUN_REDIS_V2_INTEGRATION') != '1',
    reason='Opt-in disposable Docker Redis integration only')


def docker(*args):
    return subprocess.run(['docker', *args], check=True, capture_output=True,
                          text=True, timeout=90).stdout.strip()


class DockerRedis:
    def __init__(self):
        self.token = uuid.uuid4().hex
        self.name = 'stage43-redis-' + self.token
        self.cid = None
        self.port = None

    def start(self):
        self.cid = docker('run', '--detach', '--name', self.name,
                          '--label', 'com.multiagent.stage43=' + self.token,
                          '--publish', '127.0.0.1::6379',
                          'redis:7-alpine', 'redis-server', '--save', '',
                          '--appendonly', 'no')
        self.refresh_port()
        self.wait_ready()
        with redis.Redis(host='127.0.0.1', port=self.port,
                         socket_timeout=2, socket_connect_timeout=2) as client:
            version = client.info('server')['redis_version']
            assert version.startswith('7.')
            print('STAGE43_REDIS_VERSION=' + version)

    def refresh_port(self):
        # Docker may allocate a new ephemeral host port after restart.
        info = json.loads(docker('inspect', self.cid))[0]
        binding = info['NetworkSettings']['Ports']['6379/tcp']
        assert len(binding) == 1 and binding[0]['HostIp'] == '127.0.0.1'
        self.port = int(binding[0]['HostPort'])

    def wait_ready(self):
        deadline = time.monotonic() + 30
        with redis.Redis(host='127.0.0.1', port=self.port,
                         socket_timeout=1, socket_connect_timeout=1) as client:
            while time.monotonic() < deadline:
                try:
                    if client.ping(): return
                except redis.RedisError:
                    pass
                time.sleep(0.1)
        raise RuntimeError('STAGE43_REDIS_NOT_READY')

    def client(self):
        return Redis(host='127.0.0.1', port=self.port, decode_responses=True,
                     socket_timeout=3, socket_connect_timeout=3)

    def remove(self):
        # Also covers run succeeding before its response/inspect failed.
        found = subprocess.run(['docker', 'inspect', self.name],
                               capture_output=True, text=True, timeout=30)
        if found.returncode:
            if 'No such object' in found.stderr: return
            raise RuntimeError('STAGE43_CLEANUP_INSPECT_FAILED')
        info = json.loads(found.stdout)[0]
        if info['Config']['Labels'].get('com.multiagent.stage43') != self.token:
            raise RuntimeError('STAGE43_CLEANUP_OWNERSHIP_MISMATCH')
        docker('rm', '--force', info['Id'])
        print('STAGE43_CONTAINER_REMOVED=' + self.name)


@pytest.fixture(scope='module')
def real_redis():
    container = DockerRedis()
    try:
        container.start()
        yield container
    finally:
        container.remove()


@pytest.mark.parametrize('updates,expected,final', [
    ([(10, 1)], ['APPLIED'], (10, 1)),
    ([(10, 1), (8, 2)], ['APPLIED', 'APPLIED'], (8, 2)),
    ([(8, 2), (10, 1)], ['APPLIED', 'STALE_REJECTED'], (8, 2)),
    ([(10, 1), (9, 1)], ['APPLIED', 'VERSION_CONFLICT'], (10, 1)),
    ([(10, 1), (10, 1)], ['APPLIED', 'DUPLICATE'], (10, 1)),
])
def test_actual_lua(real_redis, updates, expected, final):
    async def run():
        client = real_redis.client()
        try:
            product = 'T' + uuid.uuid4().hex
            service = RedisInventoryV2Service(client)
            statuses = [await service.update_inventory_v2(product, stock, version)
                        for stock, version in updates]
            assert statuses == expected
            record = await service.get_inventory_v2(product)
            assert (record.stock, record.version) == final
        finally:
            await client.aclose()
    asyncio.run(run())


def test_100_concurrent_shuffled_updates(real_redis):
    async def run():
        client = real_redis.client()
        try:
            product = 'T' + uuid.uuid4().hex
            service = RedisInventoryV2Service(client)
            gate = asyncio.Event()
            versions = list(range(1, 101)); random.Random(43).shuffle(versions)
            async def deliver(version):
                await gate.wait()
                return await service.update_inventory_v2(product, 1000-version, version)
            tasks = [asyncio.create_task(deliver(v)) for v in versions]
            gate.set()
            statuses = await asyncio.gather(*tasks)
            assert len(statuses) == 100
            assert set(statuses) <= {'APPLIED', 'STALE_REJECTED'}
            record = await service.get_inventory_v2(product)
            assert (record.stock, record.version) == (900, 100)
            print('STAGE43_CONCURRENT=' + json.dumps(dict(Counter(statuses)), sort_keys=True))
        finally:
            await client.aclose()
    asyncio.run(run())


def test_outbox_worker_real_redis(real_redis, tmp_path):
    async def run():
        db = await setup(tmp_path)
        client = real_redis.client()
        try:
            # Only this disposable container owns P001; no business Redis URL.
            await client.delete('inventory:v2:P001')
            repo = InventoryOutboxRepository(db)
            for version in range(1, 4):
                await repo.create_event('P001', 10-version, version, 'stage43-' + str(version))
            worker = InventoryOutboxWorker(repo, RedisInventoryV2Service(client), batch_size=3)
            result = await worker.run_once()
            assert result.claimed == result.delivered == 3
            assert result.failed == result.lease_lost == 0
            for version in range(1, 4):
                assert (await row(db, 'stage43-' + str(version))).status == 'DELIVERED'
            record = await RedisInventoryV2Service(client).get_inventory_v2('P001')
            assert (record.stock, record.version) == (7, 3)
            assert (await db.get_inventory('P001')).stock == 10
            assert not await client.exists('inventory:P001')
        finally:
            await client.aclose()
            await db.close()
    asyncio.run(run())


def test_restart_without_persistence_records_version_loss(real_redis):
    product = 'T' + uuid.uuid4().hex
    async def before():
        client = real_redis.client()
        try:
            service = RedisInventoryV2Service(client)
            assert await service.update_inventory_v2(product, 5, 10) == 'APPLIED'
        finally:
            await client.aclose()
    asyncio.run(before())
    old_port = real_redis.port
    docker('restart', real_redis.cid)
    real_redis.refresh_port()
    print('STAGE43_RESTART_PORT_REMAPPED=' + str(old_port != real_redis.port))
    real_redis.wait_ready()
    async def after():
        client = real_redis.client()
        try:
            service = RedisInventoryV2Service(client)
            assert await service.get_inventory_v2(product) is None
            status = await service.update_inventory_v2(product, 9, 3)
            assert status == 'APPLIED'  # Observed limitation, NOT a consistency fix.
            assert (await service.get_inventory_v2(product)).version == 3
            print('STAGE43_RESTART=version10_lost_old_version3_APPLIED_persistence_disabled')
        finally:
            await client.aclose()
    asyncio.run(after())
