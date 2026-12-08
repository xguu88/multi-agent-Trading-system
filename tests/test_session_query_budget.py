"""I-02: exact query round trips and bounded structured session prompts, offline."""
import asyncio
import json
import time

import pytest
from pydantic import ValidationError

from agents.user_profile_agent import UserProfileAgent
from models.memory_schemas import SessionTurn
from models.schemas import RecommendationRequest
from tests.test_memory_adaptation import wire_pipeline, item
from tests.test_memory_payload_validation import session_row
from tests.test_memory_payload_validation import FakeRedis


@pytest.fixture(autouse=True)
def offline_services(monkeypatch, isolated_recommendation_memory):
    from services.mcp_client import MCPClient
    async def forbidden(*args, **kwargs):
        raise AssertionError('I02 offline tests must not call external MCP tools')
    monkeypatch.setattr(MCPClient, 'call_tool', forbidden)
    isolated_recommendation_memory.features.redis = FakeRedis()


def run(coro):
    return asyncio.run(coro)


def long_query(tail='300以内手机', length=1990):
    return '说明' * ((length - len(tail)) // 2) + tail


@pytest.mark.parametrize('query', [
    '300以内手机，拍照好',
    long_query(),
    long_query('100以上，300以内'),
    long_query('推荐手机'),
    long_query('OPPO Find X8，排除二手，不要翻新'),
    '说明' * 990 + '"\\\n不要Apple',
    '说' * (2000 - len('300以内手机')) + '300以内手机',
    '"' * (2000 - len('300以内手机')) + '300以内手机',
], ids=['short', 'near-2000', 'late-price-range', 'late-category', 'late-brand-negation', 'escaped-tail', 'exact-2000', 'escape-heavy-2000'])
def test_exact_query_saved_prepared_and_collected(isolated_recommendation_memory, query):
    runtime = isolated_recommendation_memory
    RecommendationRequest(user_id='u', scene=query)
    agent = UserProfileAgent()
    async def scenario():
        prepared = await runtime.prepare('u', 's', query, {}, 'r')
        assert prepared['query'] == query
        assert prepared['context']['current_request'] == query
        behavior = await agent._collect_behavior('u', prepared['context'])
        assert behavior['current_request'] == query
        await runtime.store.save_session('u', 's', query, [item()])
        restored = await runtime.store.restore_session('u', 's')
        assert restored[-1]['need'] == query
        for scene in ['homepage', '']:
            second = await runtime.prepare('u', 's', scene, {}, 'r2')
            assert second['query'] == query
            assert second['context']['current_request'] == query
    run(scenario())


def test_current_requirement_and_session_isolation(isolated_recommendation_memory):
    runtime = isolated_recommendation_memory
    async def scenario():
        await runtime.store.save_session('u', 's', long_query('300以内手机'), [])
        current = '推荐耳机，500以内'
        prepared = await runtime.prepare('u', 's', current, {}, 'r')
        assert prepared['query'] == current
        assert prepared['context']['current_request'] == current
        for user, session in [('u', 'other'), ('other', 's'), ('u', None)]:
            clean = await runtime.prepare(user, session, 'homepage', {}, 'clean')
            assert clean['query'] == 'homepage'
            assert json.loads(clean['context']['session_memory']) == []
    run(scenario())


@pytest.mark.parametrize('budget', [256, 2000, 8000])
def test_over_budget_history_is_json_with_whole_facts(isolated_recommendation_memory, budget):
    runtime = isolated_recommendation_memory
    runtime.store.settings.session_prompt_chars = budget
    needs = ['旧需求-' + '旧' * 700 + str(i) for i in range(4)] + ['最近需求：300以内手机']
    async def scenario():
        for need in needs:
            await runtime.store.save_session('u', 's', need,
                [item('product-' + str(i)) for i in range(20)], preferences=['手机', '拍照'])
        prepared = await runtime.prepare('u', 's', 'homepage', {}, 'r')
        text = prepared['context']['session_memory']
        turns = json.loads(text)
        assert len(text) <= budget
        assert turns and turns[-1]['need'] == needs[-1]
        for turn in turns:
            SessionTurn.model_validate(turn)
            assert turn['need'] in needs
            assert set(turn.get('explicit_preferences', [])) <= {'手机', '拍照'}
            for product in turn.get('recommendations', []):
                assert product['id'].startswith('product-')
        if budget < 8000:
            assert prepared['memory'].degraded
            assert 'SESSION_PROMPT_TRIMMED' in prepared['memory'].error_codes
        assert prepared['query'] == needs[-1]
    run(scenario())


def test_latest_need_that_cannot_fit_is_omitted_not_truncated(isolated_recommendation_memory):
    runtime = isolated_recommendation_memory
    runtime.store.settings.session_prompt_chars = 256
    query = long_query()
    async def scenario():
        await runtime.store.save_session('u', 's', '更旧的耳机需求', [])
        await runtime.store.save_session('u', 's', query, [])
        prepared = await runtime.prepare('u', 's', 'homepage', {}, 'r')
        assert prepared['query'] == query
        assert prepared['context']['current_request'] == query
        assert json.loads(prepared['context']['session_memory']) == []
        assert 'SESSION_PROMPT_OMITTED' in prepared['memory'].error_codes
    run(scenario())


def test_duplicate_history_does_not_repeat_facts(isolated_recommendation_memory):
    runtime = isolated_recommendation_memory
    async def scenario():
        for _ in range(3):
            await runtime.store.save_session('u', 's', '300以内手机', [item()], preferences=['手机'])
        prepared = await runtime.prepare('u', 's', 'homepage', {}, 'r')
        turns = json.loads(prepared['context']['session_memory'])
        assert len(turns) == 1 and turns[0]['need'] == '300以内手机'
    run(scenario())


@pytest.mark.parametrize('route', ['/api/v1/recommend', '/api/v1/recommend/graph'])
def test_http_and_next_round_receive_full_query(monkeypatch, isolated_recommendation_memory, route):
    runtime = isolated_recommendation_memory
    client, profile = wire_pipeline(monkeypatch, runtime)
    import main
    calls = []
    original = main.supervisor.product_rec_agent.run
    async def capture(**kwargs):
        calls.append(kwargs['query'])
        return await original(**kwargs)
    monkeypatch.setattr(main.supervisor.product_rec_agent, 'run', capture)
    query = long_query('300以内手机')
    for scene in [query, 'homepage']:
        response = client.post(route, json={'user_id': 'u', 'session_id': 's', 'scene': scene, 'num_items': 2})
        assert response.status_code == 200
        data = response.json()
        assert data['products'] and all(p['category'] == '手机' and p['price'] <= 300 for p in data['products'])
        behavior = json.loads(profile.llm.calls[-1][-1].content.split('行为数据: ', 1)[1])
        assert behavior['current_request'] == query
        json.loads(behavior['session_memory'])
    assert calls == [query] * 4  # recall + rank on each request
    assert run(runtime.store.restore_session('u', 's'))[-1]['need'] == query


def test_i04_errors_and_old_rows_stay_compatible(isolated_recommendation_memory):
    runtime = isolated_recommendation_memory
    async def scenario():
        await session_row(runtime.store, json.dumps({'need': '300以内手机'}), user='other')
        old = await runtime.prepare('other', 's', 'homepage', {}, 'r')
        assert old['query'] == '300以内手机'
        await session_row(runtime.store, '[]')
        current = long_query()
        bad = await runtime.prepare('u', 's', current, {}, 'r2')
        assert bad['query'] == current
        assert bad['context']['current_request'] == current
        assert bad['memory'].degraded and 'MEMORY_SCHEMA_ERROR' in bad['memory'].error_codes
        assert json.loads(bad['context']['session_memory']) == []
    run(scenario())


def test_http_length_limit_is_unchanged():
    assert len(RecommendationRequest(user_id='u', scene='字' * 2000).scene) == 2000
    with pytest.raises(ValidationError):
        RecommendationRequest(user_id='u', scene='字' * 2001)


def test_prompt_bound_and_local_budget_cost(isolated_recommendation_memory):
    runtime = isolated_recommendation_memory
    agent = UserProfileAgent()
    async def scenario():
        for _ in range(5):
            await runtime.store.save_session('u', 's', long_query(), [item()])
        start = time.perf_counter()
        prepared = await runtime.prepare('u', 's', long_query(), {}, 'r')
        elapsed = (time.perf_counter() - start) * 1000
        data = await agent._collect_behavior('u', prepared['context'])
        prompt = json.dumps(data, ensure_ascii=False)
        assert len(data['current_request']) <= 2000
        assert len(data['session_memory']) <= runtime.store.settings.session_prompt_chars
        json.loads(data['session_memory'])
        # Record measurements, not a noisy wall-time assertion or token estimate.
        print(f'I02_PROFILE_JSON_CHARS={len(prompt)} PREPARE_MS={elapsed:.3f}')
    run(scenario())


def test_budget_does_not_mutate_history_and_is_cpu_bounded():
    from services.session_prompt import build_session_prompt
    turns = [{'need': '需要' + str(i) + '字' * 1800,
              'explicit_preferences': ['手机'],
              'recommendations': [{'id': str(j), 'category': '手机', 'price': 100} for j in range(20)]}
             for i in range(20)]
    original = json.dumps(turns, ensure_ascii=False)
    start = time.perf_counter()
    for _ in range(100):
        encoded, code, retained = build_session_prompt(turns, 2000)
        assert len(encoded) <= 2000 and retained == len(json.loads(encoded))
        assert json.loads(encoded)[-1]['need'] == turns[-1]['need']
    mean_ms = (time.perf_counter() - start) * 10
    assert json.dumps(turns, ensure_ascii=False) == original
    print(f'I02_BUDGET_MEAN_MS={mean_ms:.3f} HISTORY_INPUT_CHARS={len(original)} HISTORY_OUTPUT_CHARS={len(encoded)}')


@pytest.mark.parametrize('route', ['/api/v1/recommend', '/api/v1/recommend/graph'])
def test_new_constraint_overrides_conflicting_history_in_both_apis(monkeypatch, isolated_recommendation_memory, route):
    runtime = isolated_recommendation_memory
    run(runtime.store.save_session('u', 's', '1000以内耳机', []))
    client, profile = wire_pipeline(monkeypatch, runtime)
    query = long_query('300以内手机')
    response = client.post(route, json={'user_id': 'u', 'session_id': 's', 'scene': query, 'num_items': 2})
    assert response.status_code == 200
    products = response.json()['products']
    assert products and all(p['category'] == '手机' and p['price'] <= 300 for p in products)
    behavior = json.loads(profile.llm.calls[-1][-1].content.split('行为数据: ', 1)[1])
    assert behavior['current_request'] == query
