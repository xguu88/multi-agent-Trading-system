"""Public response contract only: no external services or order execution."""
import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import Field, ValidationError

from agents.order_agent import OrderAgentResult
from models.memory_schemas import MemoryStatus, StrategyStatus
from models.schemas import (AgentResult, InventoryResult, MarketingCopyResult, Product,
                            ProductRecResult, RecommendationResponse, StockState,
                            UserProfile, UserProfileResult)
from services.recommendation_memory import RecommendationMemory
from services.mcp_client import MCPClient
from tests.test_memory_adaptation import store, wire_pipeline


SECRET = 'PRIVATE_HISTORY_AND_DEBUG_SENTINEL'


class FakeRedis:
    def __init__(self): self.set_calls = 0
    async def set(self, *args, **kwargs):
        self.set_calls += 1
        raise AssertionError('I-05 forbids publishing derived snapshots')


@pytest.fixture(autouse=True)
def no_external_mcp(monkeypatch):
    async def forbidden(*args, **kwargs):
        raise AssertionError('Serialization tests must not execute MCP tools')
    monkeypatch.setattr(MCPClient, 'call_tool', forbidden)


def samples():
    p = Product(product_id='P001', name='手机', category='手机', price=200, stock=5)
    return {
        'base': AgentResult(agent_name='generic', data={'internal_debug': SECRET}),
        'user_profile': UserProfileResult(profile=UserProfile(user_id='u', segments=['active'],
            preferred_categories=['手机'], price_range=(0, 300), recent_views=[SECRET],
            recent_purchases=[SECRET], city=SECRET, real_time_tags={'private': SECRET}),
            data={'raw_analysis': SECRET, 'generation_attempts': 2, 'memory_degraded': True,
                  'memory_error_code': 'MEMORY_JSON_ERROR', 'explicit_preferences': {'private': SECRET}},
            degraded=True, error_code='MEMORY_JSON_ERROR'),
        'product_rec': ProductRecResult(products=[p], recall_strategy='hybrid',
            data={'candidate_count': 2, 'rag_used': True, 'executed_strategy': 'relevance',
                  'internal_debug': SECRET}),
        'inventory': InventoryResult(available_products=['P001'], purchase_limits={'P001': 1},
            stock_states={'P001': StockState(stock=5, status='degraded_in_stock', source='product_stock')},
            low_stock_alerts=[{'product_id': 'P001', 'name': '手机', 'current_stock': 5,
                               'level': 'warning', 'action': 'plan_restock', 'debug': SECRET}],
            data={'available_count': 1}, degraded=True, error_code='INVENTORY_DEGRADED'),
        'marketing_copy': MarketingCopyResult(copies=[{'product_id': 'P001', 'copy': '手机推荐'}],
            prompt_template_used='default', data={'raw_response': SECRET, 'generation_attempts': 1}),
        'order': OrderAgentResult(order={'order_id': 'offline-order', 'status': 'SUCCESS',
            'product_id': 'P001', 'quantity': 1, 'debug': SECRET}, data={'internal_debug': SECRET}),
    }


def response(results=None):
    return RecommendationResponse(request_id='r', user_id='u', agent_results=results or samples(),
        memory=MemoryStatus(session_id='s', degraded=True, error_codes=['SESSION_PROMPT_TRIMMED']),
        experiment=StrategyStatus(mode='fixed', strategy='relevance', exposure_id='offline-exposure'))


PUBLIC_FIELDS = [
    ('base', set()), ('user_profile', {'profile'}),
    ('product_rec', {'products', 'recall_strategy'}),
    ('inventory', {'available_products', 'stock_states', 'low_stock_alerts', 'purchase_limits'}),
    ('marketing_copy', {'copies', 'prompt_template_used'}), ('order', {'order'}),
]


@pytest.mark.parametrize('agent,fields', PUBLIC_FIELDS)
@pytest.mark.parametrize('serialization', ['python', 'json', 'http'])
def test_declared_public_fields_survive_all_serializers(agent, fields, serialization):
    source = samples()
    result = response(source)
    # Internal results remain intact; public response construction executes no Agent.
    assert type(source[agent]) is type(samples()[agent])
    if serialization == 'python':
        payload = result.model_dump(mode='json')
    elif serialization == 'json':
        payload = json.loads(result.model_dump_json())
    else:
        app = FastAPI()
        @app.get('/result', response_model=RecommendationResponse)
        def endpoint(): return result
        reply = TestClient(app).get('/result')
        assert reply.status_code == 200
        payload = reply.json()
    output = payload['agent_results'][agent]
    assert fields <= output.keys()
    assert {'agent_name', 'success', 'latency_ms', 'error', 'data', 'confidence',
            'degraded', 'error_code'} <= output.keys()
    assert payload['memory']['error_codes'] == ['SESSION_PROMPT_TRIMMED']
    assert payload['experiment']['exposure_id'] == 'offline-exposure'


def test_public_nested_results_and_operational_metadata():
    data = response().model_dump(mode='json')['agent_results']
    assert data['user_profile']['profile']['preferred_categories'] == ['手机']
    assert data['user_profile']['data']['memory_error_code'] == 'MEMORY_JSON_ERROR'
    assert data['product_rec']['products'][0]['product_id'] == 'P001'
    assert data['product_rec']['data']['rag_used'] is True  # Existing runtime probe contract.
    assert data['inventory']['stock_states']['P001']['source'] == 'product_stock'
    assert data['marketing_copy']['copies'][0]['copy'] == '手机推荐'
    assert data['order']['order']['quantity'] == 1


def test_private_payloads_and_exception_details_are_not_public():
    source = samples()
    source['base'].error = SECRET
    source['base'].success = False
    result = response(source)
    assert SECRET not in result.model_dump_json()
    assert source['user_profile'].data['raw_analysis'] == SECRET
    assert source['base'].error == SECRET  # Redaction is a response projection, not mutation.
    profile = result.model_dump()['agent_results']['user_profile']['profile']
    assert not {'recent_views', 'recent_purchases', 'real_time_tags', 'age', 'gender', 'city'} & profile.keys()


def test_undeclared_subclass_fields_cannot_expand_public_contract():
    class InternalRec(ProductRecResult):
        raw_prompt: str = SECRET
        new_debug: dict = Field(default_factory=lambda: {'private': SECRET})
    class InternalProduct(Product):
        private_history: str = SECRET
    class FutureResult(AgentResult):
        new_sensitive_field: str = SECRET
    rec = InternalRec(products=[InternalProduct(product_id='P001', name='手机', category='手机', price=200)])
    result = response({'product_rec': rec, 'future': FutureResult(agent_name='new_agent', data={'raw': SECRET})})
    data = result.model_dump(mode='json')['agent_results']
    assert 'products' in data['product_rec']
    assert SECRET not in result.model_dump_json()
    assert data['future']['data'] == {}


@pytest.mark.parametrize('code', ['MEMORY_JSON_ERROR', 'MEMORY_SCHEMA_ERROR', 'SESSION_PROMPT_OMITTED'])
def test_failure_and_degradation_codes_are_retained(code):
    failed = AgentResult(agent_name='user_profile', success=False, confidence=0,
                         degraded=True, error_code=code, error=SECRET)
    result = response({'user_profile': failed}).model_dump()['agent_results']['user_profile']
    assert result['success'] is False and result['degraded'] is True
    assert result['error_code'] == code and result['confidence'] == 0


def test_response_json_roundtrip_and_openapi_have_explicit_business_schemas():
    original = response()
    roundtrip = RecommendationResponse.model_validate_json(original.model_dump_json())
    assert roundtrip.model_dump(mode='json') == original.model_dump(mode='json')
    app = FastAPI()
    @app.get('/result', response_model=RecommendationResponse)
    def endpoint(): return original
    schemas = app.openapi()['components']['schemas']
    alternatives = schemas['RecommendationResponse']['properties']['agent_results']['additionalProperties']['anyOf']
    declared = [schemas[s['$ref'].split('/')[-1]]['properties'] for s in alternatives]
    for _, fields in PUBLIC_FIELDS[1:]:
        assert any(fields <= props.keys() for props in declared)
    assert all('raw_prompt' not in props and 'raw_response' not in props for props in declared)
    assert TestClient(app).get('/result').json() == original.model_dump(mode='json')


def test_malformed_declared_business_data_is_not_silently_cropped():
    with pytest.raises(ValidationError):
        response({'product_rec': {'agent_name': 'product_rec', 'products': ['invalid']}})


def test_plain_model_dump_keeps_copy_alias_and_projects_without_mutating_internal_result():
    internal = samples()
    public = response(internal)
    assert isinstance(internal['product_rec'], ProductRecResult)
    assert not isinstance(public.agent_results['product_rec'], ProductRecResult)
    assert public.model_dump()['agent_results']['marketing_copy']['copies'][0] == {
        'product_id': 'P001', 'copy': '手机推荐'}
    assert internal['user_profile'].profile.recent_views == [SECRET]


def test_order_failure_does_not_expose_provider_error_or_repeat_order():
    internal = OrderAgentResult(success=False, degraded=True, error_code='MCP_BUSINESS_ERROR',
        error=SECRET, order={'order_id': 'offline', 'status': 'FAILED',
                            'product_id': 'P001', 'quantity': 1, 'error': SECRET})
    payload = response({'order': internal})
    assert payload.agent_results['order'].success is False
    assert payload.model_dump()['agent_results']['order']['order']['status'] == 'FAILED'
    assert SECRET not in payload.model_dump_json()


@pytest.mark.parametrize('path', ['/api/v1/recommend', '/api/v1/recommend/graph'])
def test_actual_http_paths_share_public_contract_and_memory(monkeypatch, store, path):
    runtime = RecommendationMemory(store)
    cache = FakeRedis()
    runtime.features.redis = cache
    client, profile = wire_pipeline(monkeypatch, runtime)
    query = {'user_id': 'u', 'session_id': 's', 'scene': '300以内手机，拍照好', 'num_items': 2}
    first = client.post(path, json=query)
    assert first.status_code == 200
    payload = first.json()
    assert 'profile' in payload['agent_results']['user_profile']
    assert 'stock_states' in payload['agent_results']['inventory']
    recs = [r for r in payload['agent_results'].values() if r['agent_name'] == 'product_rec']
    assert recs and all('products' in r for r in recs)
    assert 'copies' in payload['agent_results']['marketing_copy']
    assert all('raw_analysis' not in r['data'] and 'raw_response' not in r['data']
               for r in payload['agent_results'].values())
    second = client.post(path, json={**query, 'scene': 'homepage'}).json()
    assert second['memory']['restored_turns'] == 1
    assert second['experiment']['strategy'] == first.json()['experiment']['strategy']
    assert len(profile.llm.calls) == 2  # Projection must not repeat generation.
    assert cache.set_calls == 0
    api = client.get('/openapi.json').json()
    for route in ['/api/v1/recommend', '/api/v1/recommend/graph']:
        assert api['paths'][route]['post']['responses']['200']['content']['application/json']['schema'] == {
            '$ref': '#/components/schemas/RecommendationResponse'}
    assert 'anyOf' in api['components']['schemas']['RecommendationResponse']['properties']['agent_results']['additionalProperties']


@pytest.mark.parametrize('path', ['/api/v1/recommend', '/api/v1/recommend/graph'])
def test_http_preserves_payload_degradation_and_budget_codes(monkeypatch, store, path):
    from services.memory_validation import MemoryPayloadError
    runtime = RecommendationMemory(store)
    client, profile = wire_pipeline(monkeypatch, runtime)
    async def corrupt(*args):
        raise MemoryPayloadError('MEMORY_JSON_ERROR', 'features')
    monkeypatch.setattr(store, 'features', corrupt)
    long_query = '需' * 1990 + '300以内手机'
    request = {'user_id': 'u', 'session_id': 's', 'scene': long_query, 'num_items': 2}
    assert client.post(path, json=request).status_code == 200
    result = client.post(path, json={**request, 'scene': 'homepage'})
    assert result.status_code == 200
    payload = result.json()
    assert {'MEMORY_JSON_ERROR', 'HISTORY_READ_FAILED', 'SESSION_PROMPT_OMITTED'} <= set(payload['memory']['error_codes'])
    agent = payload['agent_results']['user_profile']
    assert agent['success'] is True and agent['degraded'] is True
    assert agent['data']['memory_error_code'] == 'MEMORY_JSON_ERROR'
    assert long_query in profile.llm.calls[-1][-1].content
