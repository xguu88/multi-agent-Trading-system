"""I-04 regression tests: temporary SQLite, fake LLM/cache and offline HTTP."""
import asyncio
import json

import pytest
from sqlalchemy import text

from agents.user_profile_agent import UserProfileAgent
from models.memory_schemas import BehaviorEvent
from services.recommendation_memory import RecommendationMemory, PersistentFeatureStore
from tests.test_memory_adaptation import wire_pipeline, FakeLLM


def run(coro):
    return asyncio.run(coro)


class FakeRedis:
    def __init__(self):
        self.values = {}

    async def set(self, key, value, ex):
        self.values[key] = value


async def session_row(store, payload, user='u', session='s'):
    async with store.transaction() as conn:
        await conn.execute(text(
            'INSERT INTO session_turns(user_id,session_id,payload,created) VALUES (:u,:s,:p,:t)'),
            {'u': user, 's': session, 'p': payload, 't': store.clock()})


async def event_row(store, payload, kind='preference', user='u', eid='bad'):
    async with store.transaction() as conn:
        await conn.execute(text(
            'INSERT INTO memory_events(event_id,user_id,kind,payload,occurred) VALUES (:e,:u,:k,:p,:t)'),
            {'e': eid, 'u': user, 'k': kind, 'p': payload, 't': store.clock()})


BAD_SESSIONS = [
    ('sensitive-not-json', 'MEMORY_JSON_ERROR'),
    ('[]', 'MEMORY_SCHEMA_ERROR'),
    ('{}', 'MEMORY_SCHEMA_ERROR'),
    ('{"need": 123}', 'MEMORY_SCHEMA_ERROR'),
    ('{"need":"old","explicit_preferences":"手机"}', 'MEMORY_SCHEMA_ERROR'),
    ('{"need":"old","explicit_preferences":[42]}', 'MEMORY_SCHEMA_ERROR'),
    ('{"need":"old","recommendations":[{"id":"P","category":42,"price":1}]}', 'MEMORY_SCHEMA_ERROR'),
    ('{"schema_version":99,"need":"old"}', 'MEMORY_SCHEMA_ERROR'),
]


@pytest.mark.parametrize('payload,code', BAD_SESSIONS)
def test_bad_session_is_explicit_cold_start(isolated_recommendation_memory, payload, code):
    runtime = isolated_recommendation_memory
    async def scenario():
        await session_row(runtime.store, payload)
        prepared = await runtime.prepare('u', 's', 'homepage', {}, 'r')
        assert prepared['query'] == 'homepage'
        assert prepared['memory'].restored_turns == 0
        assert prepared['memory'].degraded
        assert code in prepared['memory'].error_codes
        assert json.loads(prepared['context']['session_memory']) == []
    run(scenario())


def test_legacy_valid_session_and_other_user_are_preserved(isolated_recommendation_memory):
    store = isolated_recommendation_memory.store
    async def scenario():
        # Older rows can omit fields with defined empty defaults, and have extra metadata.
        await session_row(store, json.dumps({'need': '300以内手机', 'legacy_note': 'ignored'}), user='other')
        await session_row(store, '[]')
        turns = await store.restore_session('other', 's')
        assert turns[0]['need'] == '300以内手机'
        assert turns[0]['recommendations'] == []
        assert await store.restore_session('other', 'different') == []
        assert await store.restore_session('u', None) == []
    run(scenario())


@pytest.mark.parametrize('payload', ['not-json', '[]', '{}', '{"categories":"手机"}', '{"categories":[42]}'])
def test_bad_event_cannot_enter_prompt(isolated_recommendation_memory, payload):
    store = isolated_recommendation_memory.store
    cache = FakeRedis()
    features = PersistentFeatureStore(store, cache)
    agent = UserProfileAgent()
    agent.llm = FakeLLM()
    agent.feature_store = features
    async def scenario():
        await event_row(store, payload)
        result = await agent.run(user_id='u', context={'current_request': '手机'})
        assert result.degraded and result.data['memory_degraded']
        assert result.data['memory_error_code'] in {'MEMORY_JSON_ERROR', 'MEMORY_SCHEMA_ERROR'}
        prompt = agent.llm.calls[-1][-1].content
        assert '"recent_views": []' in prompt and '"recent_purchases": []' in prompt
        assert '"source": "cold_start"' in prompt
        assert not cache.values  # Never cache a rejected snapshot as trustworthy history.
    run(scenario())


@pytest.mark.parametrize('route', ['/api/v1/recommend', '/api/v1/recommend/graph'])
@pytest.mark.parametrize('payload,code', BAD_SESSIONS)
def test_both_apis_continue_with_explicit_query(monkeypatch, isolated_recommendation_memory, route, payload, code):
    runtime = isolated_recommendation_memory
    run(session_row(runtime.store, payload))
    client, profile = wire_pipeline(monkeypatch, runtime)
    response = client.post(route, json={'user_id': 'u', 'session_id': 's',
                                      'scene': '300以内手机', 'num_items': 2})
    assert response.status_code == 200
    data = response.json()
    assert data['memory']['degraded'] and code in data['memory']['error_codes']
    assert data['products'] and all(p['category'] == '手机' and p['price'] <= 300 for p in data['products'])
    assert '300以内手机' in profile.llm.calls[-1][-1].content


@pytest.mark.parametrize('route', ['/api/v1/recommend', '/api/v1/recommend/graph'])
def test_bad_long_term_history_has_visible_api_status(monkeypatch, isolated_recommendation_memory, route):
    runtime = isolated_recommendation_memory
    run(event_row(runtime.store, '{"categories":[{"secret":"sentinel-secret"}]}'))
    client, profile = wire_pipeline(monkeypatch, runtime)
    response = client.post(route, json={'user_id': 'u', 'scene': '手机', 'num_items': 2})
    assert response.status_code == 200
    assert response.json()['memory']['degraded']
    assert 'MEMORY_SCHEMA_ERROR' in response.json()['memory']['error_codes']
    assert 'sentinel-secret' not in profile.llm.calls[-1][-1].content


def test_bad_history_does_not_poison_other_user(isolated_recommendation_memory):
    runtime = isolated_recommendation_memory
    async def scenario():
        await event_row(runtime.store, '[]')
        await runtime.store.record_event(BehaviorEvent(event_id='ok', user_id='other',
            event_type='preference', categories=['手机']))
        data = await runtime.features.get_user_features('other')
        assert data['explicit_preferences']['categories'] == ['手机']
    run(scenario())


def test_unknown_program_errors_are_not_history_absence(monkeypatch, isolated_recommendation_memory):
    runtime = isolated_recommendation_memory
    async def broken(*args, **kwargs):
        raise RuntimeError('programming-bug')
    monkeypatch.setattr(runtime.store, 'restore_session', broken)
    with pytest.raises(RuntimeError, match='programming-bug'):
        run(runtime.prepare('u', 's', '手机', {}, 'r'))
    monkeypatch.setattr(runtime.store, 'features', broken)
    agent = UserProfileAgent()
    agent.feature_store = runtime.features
    with pytest.raises(RuntimeError, match='programming-bug'):
        run(agent._collect_behavior('u', {}))


def test_invalid_snapshot_from_adapter_is_rejected(isolated_recommendation_memory, monkeypatch):
    runtime = isolated_recommendation_memory
    async def wrong(*args):
        return {'user_id': 'u', 'source': 'sqlite_history', 'recent_views': [123]}
    monkeypatch.setattr(runtime.store, 'features', wrong)
    agent = UserProfileAgent()
    agent.feature_store = runtime.features
    data = run(agent._collect_behavior('u', {}))
    assert data['memory_degraded'] and data['memory_error_code'] == 'MEMORY_SCHEMA_ERROR'
    assert data['recent_views'] == []


def test_old_event_is_not_revalidated_against_submission_window(isolated_recommendation_memory):
    store = isolated_recommendation_memory.store
    async def scenario():
        await event_row(store, json.dumps({'categories': ['手机'], 'occurred_at': '2000-01-01T00:00:00Z'}))
        # Retention uses the row timestamp, not a new seven-day ingestion validator.
        data = await store.features('u')
        assert data['explicit_preferences']['categories'] == ['手机']
    run(scenario())


@pytest.mark.parametrize('payload', [
    {'user_id': 'u', 'recent_views': 'P001'},
    {'user_id': 'u', 'explicit_preferences': {'categories': [42]}},
    {'user_id': 'u', 'historical_behavior': []},
    {'user_id': 'u', 'view_count_24h': True},
    {'user_id': 'u', 'schema_version': 2},
    {'source': 'sqlite_history'},
    [],
])
def test_snapshot_boundary_rejects_invalid_shapes(isolated_recommendation_memory, monkeypatch, payload):
    runtime = isolated_recommendation_memory
    cache = FakeRedis()
    async def wrong(*args):
        return payload
    monkeypatch.setattr(runtime.store, 'features', wrong)
    features = PersistentFeatureStore(runtime.store, cache)
    agent = UserProfileAgent()
    agent.feature_store = features
    data = run(agent._collect_behavior('u', {}))
    assert data['source'] == 'cold_start' and data['memory_error_code'] == 'MEMORY_SCHEMA_ERROR'
    assert not cache.values


def test_owner_mismatch_is_rejected(isolated_recommendation_memory, monkeypatch):
    runtime = isolated_recommendation_memory
    async def wrong(*args):
        return {'user_id': 'different', 'recent_views': ['foreign-product']}
    monkeypatch.setattr(runtime.store, 'features', wrong)
    agent = UserProfileAgent()
    agent.feature_store = runtime.features
    data = run(agent._collect_behavior('u', {}))
    assert data['memory_error_code'] == 'MEMORY_OWNER_MISMATCH'
    assert 'foreign-product' not in json.dumps(data)


def test_bad_row_is_logically_isolated_not_deleted_and_logs_are_safe(isolated_recommendation_memory, capsys):
    runtime = isolated_recommendation_memory
    secret = 'do-not-log-private-history'
    async def scenario():
        await session_row(runtime.store, json.dumps({'need': secret, 'explicit_preferences': [42]}))
        prepared = await runtime.prepare('u', 's', '手机', {}, 'r')
        assert prepared['query'] == '手机' and prepared['memory'].degraded
        async with runtime.store.transaction() as conn:
            payload = await conn.scalar(text('SELECT payload FROM session_turns WHERE user_id=:u'), {'u': 'u'})
        assert secret in payload  # No implicit destructive quarantine/migration.
    run(scenario())
    output = capsys.readouterr().out
    assert 'MEMORY_SCHEMA_ERROR' in output and secret not in output


def test_mixed_good_and_bad_session_is_fail_closed(isolated_recommendation_memory):
    runtime = isolated_recommendation_memory
    async def scenario():
        await session_row(runtime.store, json.dumps({'need': 'old need'}))
        await session_row(runtime.store, '[]')
        prepared = await runtime.prepare('u', 's', 'homepage', {}, 'r')
        assert prepared['query'] == 'homepage' and prepared['memory'].restored_turns == 0
    run(scenario())


def test_valid_snapshot_is_read_without_cache_publication(isolated_recommendation_memory):
    runtime = isolated_recommendation_memory
    cache = FakeRedis()
    async def scenario():
        await runtime.store.record_event(BehaviorEvent(event_id='ok', user_id='u',
            event_type='view', product_id='P001'))
        features = PersistentFeatureStore(runtime.store, cache)
        data = await features.get_user_features('u')
        assert data['recent_views'] == ['P001']
        assert not cache.values
        assert features.ttl == max(8 * 86400, runtime.store.settings.feature_ttl_seconds)
    run(scenario())
