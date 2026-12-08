"""I-03: complete windows, independent preferences and bounded samples, offline."""
import asyncio
import json
import statistics
import time
import tracemalloc

import pytest
from sqlalchemy import text

from models.memory_schemas import BehaviorEvent, FeatureSnapshot
from services.memory_validation import MemoryPayloadError
from tests.test_memory_adaptation import store, wire_pipeline
from tests.test_memory_payload_validation import FakeRedis


def run(coro):
    return asyncio.run(coro)


@pytest.fixture(autouse=True)
def offline_services(monkeypatch, isolated_recommendation_memory):
    from services.mcp_client import MCPClient
    async def forbidden(*args, **kwargs):
        raise AssertionError('I03 must not call external MCP tools')
    monkeypatch.setattr(MCPClient, 'call_tool', forbidden)
    isolated_recommendation_memory.features.redis = FakeRedis()


async def insert_rows(store, rows):
    # Raw inserts deliberately exercise persisted legacy/corrupt read boundaries.
    async with store.transaction() as conn:
        await conn.execute(text('INSERT INTO memory_events VALUES (:id,:u,:k,:p,:t)'), rows)


def row(store, eid, kind='view', user='U001', age=0, payload=None):
    if payload is None:
        payload = json.dumps({'product_id': 'P' + eid, 'categories': []})
    return {'id': eid, 'u': user, 'k': kind, 'p': payload, 't': store.clock() - age}


async def many(store, kind='view', count=1100, user='U001', prefix='e'):
    await insert_rows(store, [row(store, f'{prefix}{i:05}', kind, user, age=10)
                             for i in range(count)])


async def preference(store, eid='pref', categories=None, user='U001'):
    await store.record_event(BehaviorEvent(event_id=eid, user_id=user,
        event_type='preference', categories=categories or ['摄影']))


@pytest.mark.parametrize('kinds', [('view',), ('click',), ('view', 'click')])
def test_preference_survives_more_than_1000_newer_events(store, kinds):
    async def scenario():
        await preference(store)
        store.clock.now += 20
        for kind in kinds:
            await many(store, kind, prefix=kind)
        data = await store.features('U001')
        assert data['explicit_preferences']['categories'] == ['摄影']
        FeatureSnapshot.model_validate(data)
    run(scenario())


@pytest.mark.parametrize('kinds', [('view',), ('click',), ('view', 'click')])
def test_full_window_counts_equal_sql_not_sample_size(store, kinds):
    async def scenario():
        for kind in kinds:
            await many(store, kind, prefix=kind)
        data = await store.features('U001')
        async with store.transaction() as conn:
            for kind, field, seconds in [('view', 'view_count_24h', 86400),
                                          ('click', 'click_count_1h', 3600)]:
                expected = await conn.scalar(text(
                    'SELECT COUNT(*) FROM memory_events WHERE user_id=:u AND kind=:k AND occurred>=:t'),
                    {'u': 'U001', 'k': kind, 't': store.clock() - seconds})
                assert data[field] == expected
        assert len(data['recent_views']) == (20 if 'view' in kinds else 0)
        # Same-time order remains descending event_id, not insertion order.
        if 'view' in kinds:
            assert data['recent_views'][0] == 'Pview01099'
        assert data['recent_views'] == data['historical_behavior']['recent_views']
    run(scenario())


def test_latest_preference_replaces_not_merges_and_retains_old_legacy(store):
    async def scenario():
        await preference(store)
        store.clock.now += 20
        await many(store)
        await preference(store, 'updated', ['手机'])
        assert (await store.features('U001'))['explicit_preferences']['categories'] == ['手机']
        # Equal timestamps use the existing event_id DESC tie break, version absent is legal.
        await insert_rows(store, [row(store, 'zz', 'preference', payload='{"categories":["存储"]}')])
        assert (await store.features('U001'))['explicit_preferences']['categories'] == ['存储']
    run(scenario())


def test_retention_boundary_and_expired_preference(store):
    async def scenario():
        days = max(7, store.settings.memory_retention_days)
        await insert_rows(store, [row(store, 'old', 'preference', age=days*86400 + 1,
                                     payload='{"categories":["old"]}'),
                                 row(store, 'boundary', 'preference', age=days*86400,
                                     payload='{"categories":["摄影"]}')])
        assert (await store.features('U001'))['explicit_preferences']['categories'] == ['摄影']
        store.clock.now += 1
        data = await store.features('U001')
        assert data['explicit_preferences']['categories'] == [] and data['cold_start']
    run(scenario())


def test_clear_cutoff_and_no_resurrection(store):
    async def scenario():
        await preference(store)
        store.clock.now += 1
        await store.clear_user('U001')
        assert (await store.features('U001'))['cold_start']
        # Simulate a stale restored row; cutoff must also protect the read boundary.
        await insert_rows(store, [row(store, 'stale', 'preference', age=1,
                                     payload='{"categories":["摄影"]}'),
                                 row(store, 'at-cutoff', age=0)])
        data = await store.features('U001')
        assert data['cold_start'] and data['view_count_24h'] == 0
        store.clock.now += 1
        await preference(store, 'new', ['手机'])
        assert (await store.features('U001'))['explicit_preferences']['categories'] == ['手机']
    run(scenario())


@pytest.mark.parametrize('kind,window,field', [('view', 86400, 'view_count_24h'),
                                             ('click', 3600, 'click_count_1h')])
def test_window_boundaries_and_allowed_future_skew(store, kind, window, field):
    async def scenario():
        await insert_rows(store, [row(store, str(i), kind, age=age)
            for i, age in enumerate([window+0.01, window, window-0.01, 0, -30])])
        # Existing contract is inclusive lower bound, with no new upper-now cutoff.
        assert (await store.features('U001'))[field] == 4
    run(scenario())


def test_receipt_idempotency_user_isolation_and_duplicate_product_semantics(store):
    async def scenario():
        e = BehaviorEvent(event_id='duplicate', user_id='U001', event_type='view', product_id='P')
        assert await store.record_event(e) == 'saved'
        assert await store.record_event(e) == 'duplicate'
        await store.record_event(e.model_copy(update={'event_id': 'distinct'}))
        await preference(store, 'other-pref', ['耳机'], 'U002')
        await many(store, 'click', user='U002')
        first, second = await store.features('U001'), await store.features('U002')
        assert first['view_count_24h'] == 2 and first['recent_views'] == ['P', 'P']
        assert first['click_count_1h'] == 0 and first['explicit_preferences']['categories'] == []
        assert second['click_count_1h'] == 1100 and second['view_count_24h'] == 0
        assert second['explicit_preferences']['categories'] == ['耳机']
    run(scenario())


@pytest.mark.parametrize('payload,code', [
    ('not-json', 'MEMORY_JSON_ERROR'), ('[]', 'MEMORY_SCHEMA_ERROR'),
    ('{"schema_version":2,"product_id":"P"}', 'MEMORY_SCHEMA_ERROR'),
    ('{"user_id":"U002","product_id":"P"}', 'MEMORY_OWNER_MISMATCH'),
    ('{"event_id":"wrong","product_id":"P"}', 'MEMORY_OWNER_MISMATCH'),
    ('{"event_type":"click","product_id":"P"}', 'MEMORY_SCHEMA_ERROR'),
    ('{"product_id":123}', 'MEMORY_SCHEMA_ERROR'),
])
def test_corruption_beyond_recent_1000_still_rejects_snapshot(store, payload, code):
    async def scenario():
        await insert_rows(store, [row(store, 'bad', age=30, payload=payload)])
        await many(store)
        with pytest.raises(MemoryPayloadError) as exc:
            await store.features('U001')
        assert exc.value.code == code and exc.value.domain == 'history'
        assert (await store.features('U002'))['cold_start']
    run(scenario())


@pytest.mark.parametrize('route', ['/api/v1/recommend', '/api/v1/recommend/graph'])
@pytest.mark.parametrize('corrupt', [False, True])
def test_real_profile_prompt_and_both_http_paths(monkeypatch, isolated_recommendation_memory, route, corrupt):
    runtime = isolated_recommendation_memory
    async def seed():
        await preference(runtime.store, user='u')
        await many(runtime.store, user='u', prefix='view')
        await many(runtime.store, 'click', user='u', prefix='click')
        if corrupt:
            await insert_rows(runtime.store, [row(runtime.store, 'bad', user='u', age=30, payload='not-json')])
    run(seed())
    client, profile = wire_pipeline(monkeypatch, runtime)
    response = client.post(route, json={'user_id': 'u', 'session_id': 's',
        'scene': '300以内手机', 'num_items': 2})
    assert response.status_code == 200
    body = response.json()
    assert body['products'] and all(p['category'] == '手机' and p['price'] <= 300 for p in body['products'])
    prompt = profile.llm.calls[-1][-1].content
    assert '300以内手机' in prompt
    if corrupt:
        assert body['memory']['degraded']
        assert {'MEMORY_JSON_ERROR', 'HISTORY_READ_FAILED'} <= set(body['memory']['error_codes'])
        assert '摄影' not in prompt and 'Pview' not in prompt
        assert '"source": "cold_start"' in prompt
        assert not runtime.features.redis.values
    else:
        assert '摄影' in prompt and '"view_count_24h": 1100' in prompt
        assert '"click_count_1h": 1100' in prompt
        assert not body['memory']['degraded']


def test_unknown_program_error_is_not_normal_history(monkeypatch, store):
    import services.memory_store as module
    async def scenario():
        await many(store, count=1)
        def broken(*args, **kwargs):
            raise RuntimeError('program-bug')
        monkeypatch.setattr(module, 'validate_memory_payload', broken)
        with pytest.raises(RuntimeError, match='program-bug'):
            await store.features('U001')
    run(scenario())


def test_existing_user_time_index_supports_scoped_reads(store):
    async def scenario():
        await many(store, count=1100)
        scope = 'user_id=:u AND occurred>=:retained AND (:cutoff IS NULL OR occurred>:cutoff)'
        params = {'u': 'U001', 'retained': store.clock() - 30*86400,
                  'cutoff': None, 'start': store.clock() - 86400,
                  'after_time': store.clock() - 10, 'after_id': 'e00255'}
        queries = [
            'SELECT event_id,kind,payload,occurred FROM memory_events WHERE ' + scope + ' ORDER BY occurred,event_id LIMIT 256',
            'SELECT event_id,kind,payload,occurred FROM memory_events WHERE ' + scope + ' AND (occurred,event_id) > (:after_time,:after_id) ORDER BY occurred,event_id LIMIT 256',
            "SELECT COUNT(*) FROM memory_events WHERE " + scope + " AND occurred>=:start AND kind='view'",
            "SELECT payload FROM memory_events WHERE " + scope + " AND kind='preference' ORDER BY occurred DESC,event_id DESC LIMIT 1",
            "SELECT payload FROM memory_events WHERE " + scope + " AND kind='view' AND occurred>=:start ORDER BY occurred DESC,event_id DESC LIMIT 20",
        ]
        async with store.transaction() as conn:
            for query in queries:
                plan = (await conn.execute(text('EXPLAIN QUERY PLAN ' + query), params)).all()
                details = ' | '.join(r[3] for r in plan)
                print('\nI03_QUERY_PLAN ' + details)
                assert 'SEARCH memory_events USING INDEX memory_events_user_time' in details
                assert 'SCAN memory_events' not in details
    run(scenario())


def test_local_query_memory_measurement(store):
    async def scenario():
        await preference(store)
        store.clock.now += 20
        await many(store, count=5000, prefix='view')
        await many(store, 'click', count=5000, prefix='click')
        await store.features('U001')  # warm imports/connections before measurement
        elapsed, peaks = [], []
        for _ in range(3):
            tracemalloc.start()
            start = time.perf_counter()
            data = await store.features('U001')
            elapsed.append((time.perf_counter() - start)*1000)
            peaks.append(tracemalloc.get_traced_memory()[1])
            tracemalloc.stop()
        print(f'\nI03_MEASUREMENT rows=10001 mean_ms={statistics.mean(elapsed):.3f} '
              f'peak_bytes={max(peaks)} views={data["view_count_24h"]} '
              f'clicks={data["click_count_1h"]} prefs={data["explicit_preferences"]["categories"]}')
        assert len(data['recent_views']) <= 20
    run(scenario())
