"""I-05: deterministic races using temporary SQLite and an Event-gated cache."""
import asyncio
import json
import statistics
import time
import tracemalloc

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest
from redis.exceptions import ConnectionError as RedisConnectionError
from sqlalchemy.exc import OperationalError

from agents.user_profile_agent import UserProfileAgent
from models.memory_schemas import BehaviorEvent, FeatureSnapshot
from services.memory_store import MemoryStore
from services.memory_validation import validate_feature_snapshot
from services.recommendation_memory import PersistentFeatureStore, RecommendationMemory
from tests.test_memory_adaptation import store, FakeLLM, wire_pipeline
from tests.test_memory_event_completeness import many, preference
from tests.test_memory_payload_validation import event_row


def run(coro):
    return asyncio.run(coro)


class SyntheticCacheValues(dict):
    def __repr__(self):
        # Failed test assertions must not dump even synthetic raw snapshots.
        return f'<Fake Redis entries={len(self)}>'


class BlockingRedis:
    def __init__(self, block_set=False, set_error=None, delete_error=None):
        self.values = SyntheticCacheValues()
        self.set_calls = 0
        self.delete_calls = []
        self.set_entered = asyncio.Event()
        self.allow_set = asyncio.Event()
        if not block_set:
            self.allow_set.set()
        self.set_error, self.delete_error = set_error, delete_error

    async def set(self, key, value, ex):
        self.set_calls += 1
        self.set_entered.set()
        await self.allow_set.wait()
        if self.set_error:
            raise self.set_error
        self.values[key] = value

    async def delete(self, key):
        self.delete_calls.append(key)
        if self.delete_error:
            raise self.delete_error
        return int(self.values.pop(key, None) is not None)


@pytest.fixture(autouse=True)
def offline_services(monkeypatch, isolated_recommendation_memory):
    from services.mcp_client import MCPClient
    async def forbidden(*args, **kwargs):
        raise AssertionError('I05 must not call external MCP tools')
    monkeypatch.setattr(MCPClient, 'call_tool', forbidden)
    isolated_recommendation_memory.features.redis = BlockingRedis()


def pause_after_sqlite(monkeypatch, store, readers=1):
    """Pause complete validated reads, with no database transaction left open."""
    original = store.features
    ready, release = asyncio.Event(), asyncio.Event()
    arrived = 0
    async def paused(user):
        nonlocal arrived
        data = validate_feature_snapshot(await original(user), user)
        arrived += 1
        if arrived <= readers:
            if arrived == readers:
                ready.set()
            await release.wait()
        return data
    monkeypatch.setattr(store, 'features', paused)
    return ready, release


def memory_client(monkeypatch, store, cache):
    import services.recommendation_memory as module
    from routers.memory import router
    runtime = RecommendationMemory(store, PersistentFeatureStore(store, cache))
    monkeypatch.setattr(module, '_shared_runtime', runtime)
    app = FastAPI()
    app.include_router(router)
    return TestClient(app), runtime


def test_inflight_snapshot_cannot_reappear_after_successful_clear(monkeypatch, store):
    async def scenario():
        await preference(store)
        cache = BlockingRedis(block_set=True)
        cache.values['features:v1:U001'] = 'synthetic-legacy'
        features = PersistentFeatureStore(store, cache)
        ready, release = pause_after_sqlite(monkeypatch, store)
        task = asyncio.create_task(features.get_user_features('U001'))
        try:
            await asyncio.wait_for(ready.wait(), 2)
            store.clock.now += 1
            await store.clear_user('U001')
            assert await features.clear_cache('U001')
            assert 'features:v1:U001' not in cache.values
        finally:
            release.set()
            cache.allow_set.set()
        old = await task
        # A already-owned local snapshot is not retroactively revoked. It must
        # never be published back to shared cache after the clear completed.
        assert old['explicit_preferences']['categories'] == ['摄影']
        assert 'features:v1:U001' not in cache.values
        assert cache.set_calls == 0
        assert (await features.get_user_features('U001'))['cold_start']
    run(scenario())


def test_old_read_cannot_overwrite_new_post_clear_history(monkeypatch, store):
    async def scenario():
        await preference(store)
        cache = BlockingRedis()
        features = PersistentFeatureStore(store, cache)
        ready, release = pause_after_sqlite(monkeypatch, store)
        task = asyncio.create_task(features.get_user_features('U001'))
        try:
            await asyncio.wait_for(ready.wait(), 2)
            store.clock.now += 1
            await store.clear_user('U001')
            await features.clear_cache('U001')
            store.clock.now += 1
            await preference(store, 'new-preference', ['手机'])
            current = await features.get_user_features('U001')
            assert current['explicit_preferences']['categories'] == ['手机']
        finally:
            release.set()
        await task
        assert not cache.values and cache.set_calls == 0
        assert (await features.get_user_features('U001'))['explicit_preferences']['categories'] == ['手机']
    run(scenario())


def test_multiple_inflight_readers_and_repeated_clear(monkeypatch, store):
    async def scenario():
        await preference(store)
        cache = BlockingRedis()
        features = PersistentFeatureStore(store, cache)
        ready, release = pause_after_sqlite(monkeypatch, store, readers=4)
        tasks = [asyncio.create_task(features.get_user_features('U001')) for _ in range(4)]
        try:
            await asyncio.wait_for(ready.wait(), 3)
            for _ in range(2):
                store.clock.now += 1
                await store.clear_user('U001')
                assert await features.clear_cache('U001')
        finally:
            release.set()
        await asyncio.gather(*tasks)
        assert not cache.values and cache.set_calls == 0
        assert (await features.get_user_features('U001'))['cold_start']
    run(scenario())


def test_independent_store_instances_share_clear_without_cache_publish(monkeypatch, store):
    async def scenario():
        await preference(store)
        cache = BlockingRedis()
        other = MemoryStore(store.settings.database_url, store.settings, store.clock)
        features, other_features = PersistentFeatureStore(store, cache), PersistentFeatureStore(other, cache)
        ready, release = pause_after_sqlite(monkeypatch, store)
        task = asyncio.create_task(features.get_user_features('U001'))
        try:
            await asyncio.wait_for(ready.wait(), 2)
            store.clock.now += 1
            await other.clear_user('U001')
            await other_features.clear_cache('U001')
            assert (await other_features.get_user_features('U001'))['cold_start']
        finally:
            release.set()
            await task
            await other.close()
        assert not cache.values and cache.set_calls == 0
    run(scenario())


@pytest.mark.parametrize('users', [('U001',), ('U001', 'U002')])
def test_clear_is_exact_key_scoped_and_cross_user_safe(store, users):
    async def scenario():
        for user in ['U001', 'U002']:
            await preference(store, 'pref-' + user, ['摄影'], user)
        cache = BlockingRedis()
        cache.values = SyntheticCacheValues({'features:v1:U001': 'one', 'features:v1:U002': 'two',
                        'inventory:P001': '500', 'profile:U001': 'other-feature',
                        'behavior:U001:view': 'other-behavior'})
        features = PersistentFeatureStore(store, cache)
        async def clear(user):
            await store.clear_user(user)
            assert await features.clear_cache(user)
        await asyncio.gather(*(clear(user) for user in users))
        for user in users:
            assert (await features.get_user_features(user))['cold_start']
            assert 'features:v1:' + user not in cache.values
        if 'U002' not in users:
            assert (await features.get_user_features('U002'))['explicit_preferences']['categories'] == ['摄影']
            assert cache.values['features:v1:U002'] == 'two'
        assert cache.values['inventory:P001'] == '500'
        assert cache.values['profile:U001'] == 'other-feature'
        assert cache.values['behavior:U001:view'] == 'other-behavior'
        assert set(cache.delete_calls) == {'features:v1:' + user for user in users}
        assert cache.set_calls == 0
    run(scenario())


@pytest.mark.parametrize('error', [RedisConnectionError('offline'), OSError('offline'), TimeoutError('offline')])
def test_redis_set_failures_cannot_affect_sqlite_or_publish(store, error):
    async def scenario():
        await preference(store)
        cache = BlockingRedis(set_error=error)
        features = PersistentFeatureStore(store, cache)
        assert (await features.get_user_features('U001'))['explicit_preferences']['categories'] == ['摄影']
        assert cache.set_calls == 0 and not cache.values
    run(scenario())


@pytest.mark.parametrize('error', [RedisConnectionError('offline'), OSError('offline'), TimeoutError('offline')])
def test_sqlite_clear_and_legacy_delete_failure_is_explicit(monkeypatch, store, error):
    cache = BlockingRedis(delete_error=error)
    cache.values['features:v1:U001'] = 'synthetic-legacy-history'
    run(preference(store))
    client, runtime = memory_client(monkeypatch, store, cache)
    response = client.delete('/api/v1/users/U001/memory')
    assert response.status_code == 200
    assert response.json()['status'] == 'cleared' and response.json()['degraded']
    assert response.json()['error_code'] == 'CACHE_CLEAR_FAILED'
    assert 'features:v1:U001' in cache.values  # Do not claim physical Redis erasure.
    agent = UserProfileAgent()
    agent.llm, agent.feature_store = FakeLLM(), runtime.features
    result = run(agent.run(user_id='U001', context={}))
    assert result.success
    prompt = agent.llm.calls[-1][-1].content
    assert '摄影' not in prompt and 'synthetic-legacy-history' not in prompt
    assert '"cold_start": true' in prompt and cache.set_calls == 0


def test_sqlite_clear_failure_does_not_report_success_or_delete_cache(monkeypatch, store):
    cache = BlockingRedis()
    client, _ = memory_client(monkeypatch, store, cache)
    async def failed(user):
        raise OperationalError('safe', {}, Exception('offline'))
    monkeypatch.setattr(store, 'clear_user', failed)
    response = client.delete('/api/v1/users/U001/memory')
    assert response.status_code == 503
    assert response.json()['detail']['error_code'] == 'PERSISTENCE_UNAVAILABLE'
    assert not cache.delete_calls


def test_unexpected_cache_program_error_is_not_swallowed(store):
    async def scenario():
        features = PersistentFeatureStore(store, BlockingRedis(delete_error=RuntimeError('program-bug')))
        with pytest.raises(RuntimeError, match='program-bug'):
            await features.clear_cache('U001')
    run(scenario())


def test_blocked_legacy_delete_times_out_then_can_be_retried(store):
    async def scenario():
        cache = BlockingRedis()
        cache.values['features:v1:U001'] = 'legacy'
        entered, release = asyncio.Event(), asyncio.Event()
        original = cache.delete
        async def blocked(key):
            entered.set()
            await release.wait()
            return await original(key)
        cache.delete = blocked
        features = PersistentFeatureStore(store, cache)
        task = asyncio.create_task(features.clear_cache('U001'))
        await asyncio.wait_for(entered.wait(), 2)
        assert await task is False  # Actual wait_for timeout; no random sleep.
        assert 'features:v1:U001' in cache.values
        assert (await features.get_user_features('U001'))['cold_start']
        release.set()
        assert await features.clear_cache('U001')
        assert not cache.values and cache.set_calls == 0
    run(scenario())


def test_new_event_during_legacy_delete_is_not_blocked_or_lost(store):
    async def scenario():
        await preference(store)
        cache = BlockingRedis()
        cache.values['features:v1:U001'] = 'legacy'
        entered, release = asyncio.Event(), asyncio.Event()
        original = cache.delete
        async def blocked(key):
            entered.set()
            await release.wait()
            return await original(key)
        cache.delete = blocked
        features = PersistentFeatureStore(store, cache)
        store.clock.now += 1
        await store.clear_user('U001')
        task = asyncio.create_task(features.clear_cache('U001'))
        try:
            await asyncio.wait_for(entered.wait(), 2)
            store.clock.now += 1
            await preference(store, 'fresh', ['手机'])
            data = await features.get_user_features('U001')
            assert data['explicit_preferences']['categories'] == ['手机']
        finally:
            release.set()
        assert await task
        assert not cache.values and cache.set_calls == 0
        assert (await features.get_user_features('U001'))['explicit_preferences']['categories'] == ['手机']
    run(scenario())


def test_other_legacy_feature_namespace_is_not_disabled():
    from services.feature_store import FeatureStore
    async def scenario():
        class LegacyRedis(BlockingRedis):
            async def get(self, key):
                return self.values.get(key)
            async def zrangebyscore(self, *args):
                return []
        cache = LegacyRedis()
        features = FeatureStore(cache)
        await features.merge_offline_tags('U001', {'explicit_label': 'synthetic'})
        assert cache.set_calls == 1 and 'profile:U001' in cache.values
        data = await features.get_user_features('U001')
        assert data['offline_tags'] == {'explicit_label': 'synthetic'}
        assert 'features:v1:U001' not in cache.values
    run(scenario())


def test_no_redis_client_still_returns_valid_empty_snapshot(store):
    async def scenario():
        features = PersistentFeatureStore(store)
        data = await features.get_user_features('U001')
        FeatureSnapshot.model_validate(data)
        assert data['cold_start'] and data['explicit_preferences']['categories'] == []
        assert await features.clear_cache('U001')
    run(scenario())


def test_bad_payload_still_cold_starts_and_cannot_publish(store):
    async def scenario():
        await event_row(store, 'not-json', user='U001')
        cache = BlockingRedis()
        agent = UserProfileAgent()
        agent.feature_store, agent.llm = PersistentFeatureStore(store, cache), FakeLLM()
        result = await agent.run(user_id='U001', context={'current_request': '300以内手机'})
        assert result.degraded and result.data['memory_error_code'] == 'MEMORY_JSON_ERROR'
        assert '"source": "cold_start"' in agent.llm.calls[-1][-1].content
        assert not cache.values and cache.set_calls == 0
    run(scenario())


def test_i03_preferences_and_counts_survive_without_snapshot_cache(store):
    async def scenario():
        await preference(store)
        store.clock.now += 20
        await many(store, 'view', prefix='view')
        await many(store, 'click', prefix='click')
        cache = BlockingRedis()
        data = await PersistentFeatureStore(store, cache).get_user_features('U001')
        assert data['explicit_preferences']['categories'] == ['摄影']
        assert data['view_count_24h'] == data['click_count_1h'] == 1100
        assert len(data['recent_views']) == 20
        FeatureSnapshot.model_validate(data)
        assert cache.set_calls == 0
    run(scenario())


def test_i02_complete_query_and_clear_session_unchanged(store):
    async def scenario():
        query = '说明' * 990 + '300以内手机，排除二手'
        await store.save_session('U001', 's', query, [])
        cache = BlockingRedis()
        cache.values['features:v1:U001'] = 'legacy'
        runtime = RecommendationMemory(store, PersistentFeatureStore(store, cache))
        prepared = await runtime.prepare('U001', 's', 'homepage', {}, 'r')
        assert prepared['query'] == prepared['context']['current_request'] == query
        assert isinstance(json.loads(prepared['context']['session_memory']), list)
        await store.clear_session('U001', 's')
        assert await store.restore_session('U001', 's') == []
        assert cache.values['features:v1:U001'] == 'legacy' and not cache.delete_calls
    run(scenario())


@pytest.mark.parametrize('route', ['/api/v1/recommend', '/api/v1/recommend/graph'])
def test_both_recommendation_paths_use_post_clear_sqlite(monkeypatch, store, route):
    cache = BlockingRedis()
    runtime = RecommendationMemory(store, PersistentFeatureStore(store, cache))
    run(preference(store, user='u'))
    client, profile = wire_pipeline(monkeypatch, runtime)
    request = {'user_id': 'u', 'session_id': 's', 'scene': '300以内手机', 'num_items': 2}
    assert client.post(route, json=request).status_code == 200
    assert '摄影' in profile.llm.calls[-1][-1].content
    store.clock.now += 1
    assert client.delete('/api/v1/users/u/memory').json()['degraded'] is False
    response = client.post(route, json=request)
    assert response.status_code == 200
    assert '摄影' not in profile.llm.calls[-1][-1].content
    assert response.json()['memory']['restored_turns'] == 0
    store.clock.now += 1
    run(preference(store, 'new', ['手机'], 'u'))
    assert client.post(route, json=request).status_code == 200
    assert '"categories": ["手机"]' in profile.llm.calls[-1][-1].content
    assert len(profile.llm.calls) == 3
    assert not cache.values and cache.set_calls == 0


def test_local_read_latency_and_resource_measurement(store):
    async def scenario():
        await preference(store)
        cache = BlockingRedis()
        features = PersistentFeatureStore(store, cache)
        await features.get_user_features('U001')
        cache.set_calls = 0
        timings = []
        tracemalloc.start()
        for _ in range(10):
            start = time.perf_counter()
            await features.get_user_features('U001')
            timings.append((time.perf_counter() - start) * 1000)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        print(f'\nI05_LOCAL_READ mean_ms={statistics.mean(timings):.3f} '
              f'peak_bytes={peak} reads=10 redis_set_calls={cache.set_calls}')
    run(scenario())
