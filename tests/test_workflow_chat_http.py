"""Mounted main.app HTTP checks. Startup services are faked, never real writes."""
import ast
import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient
import pytest

import main
from routers.workflow_chat import get_workflow_api_service


@pytest.fixture
def client(monkeypatch):
    # The real app and lifespan remain in use. Replace ONLY test startup I/O.
    class FakeSync:
        def __init__(self, **kwargs): pass
        async def sync_all_products(self): return 0
        async def close(self): pass
    monkeypatch.setattr(main, 'InventorySyncService', FakeSync)
    monkeypatch.setattr(main, 'build_recommendation_graph', lambda: object())
    monkeypatch.setattr(main, 'settings', main.settings.model_copy(update={'mcp_enabled':False}))
    monkeypatch.setattr(main, 'close_shared_mcp_client', AsyncMock())
    monkeypatch.setattr(main, 'close_recommendation_memory', AsyncMock())
    monkeypatch.setattr(main.app, 'dependency_overrides', {
        **main.app.dependency_overrides,
        get_workflow_api_service:main._get_isolated_workflow_api_service})
    previous_graph = main.rec_graph
    with TestClient(main.app) as value:
        yield value
    main.rec_graph = previous_graph


def test_normal_http_request(client):
    result = client.post('/workflow/chat', json={'query':'旅行拍照手机，预算5000以内'})
    assert result.status_code == 200
    body = result.json()
    assert body['success'] and body['status'] == body['trace']['status'] == 'success'
    assert body['response']['products'] and body['trace']['intent_summary']['has_price_max']
    assert all(p['category'] == '手机' and p['price'] <= 5000 for p in body['response']['products'])
    from services.product_catalog_adapter import ProductCatalogAdapter
    catalog = {p.id: p for p in ProductCatalogAdapter().list_products()}
    for product in body['response']['products']:
        source = catalog[product['product_id']]
        assert (product['name'], product['brand'], product['price']) == (source.name, source.brand, source.price)


def test_clarification_http(client):
    result = client.post('/workflow/chat', json={'query':'手机和耳机各一个，总预算5000'})
    assert result.status_code == 200
    body = result.json()
    assert body['status'] == 'clarification' and body['needs_clarification']
    assert not body['success'] and body['response'] is None
    assert body['trace']['plan_steps'] == [] and body['clarification_question']


@pytest.mark.parametrize('payload', [{'query':''}, {'query':' '}, {'query':'x'*2001},
    {}, {'query':123}, {'query':'推荐手机','session_id':'PRIVATE_SESSION_SENTINEL'}])
def test_invalid_request_422_without_echo(client, payload):
    result = client.post('/workflow/chat', json=payload)
    assert result.status_code == 422
    assert result.json()['error_code'] == 'QUERY_ERROR'
    assert result.json()['trace']['error_stage'] == 'QUERY'
    assert 'PRIVATE_' not in result.text


def test_swagger_and_openapi_with_both_paths(client):
    assert client.get('/docs').status_code == 200
    schema = client.get('/openapi.json').json()
    assert 'post' in schema['paths']['/workflow/chat']
    assert 'post' in schema['paths']['/api/v1/recommend']
    assert 'post' in schema['paths']['/api/v1/recommend/graph']
    assert schema['paths']['/workflow/chat']['post']['responses']['200']['content']['application/json']['schema']['$ref'].endswith('/WorkflowChatResponse')


def test_original_recommend_validation_shape_unchanged(client):
    result = client.post('/api/v1/recommend', json={'user_id':'synthetic','num_items':0})
    assert result.status_code == 422
    assert 'detail' in result.json() and 'trace' not in result.json()


def test_fresh_request_scoped_workflow_dependencies():
    first = main._get_isolated_workflow_api_service()
    second = main._get_isolated_workflow_api_service()
    assert first is not second and first.workflow.query_agent is not second.workflow.query_agent
    assert first.workflow.graph_executor is not second.workflow.graph_executor
    assert first.workflow.memory_reader is first.workflow.memory_writer is None
    assert first.workflow.experiment_resolver is None


def test_concurrent_requests_do_not_share_demo_intent(client):
    def request(query): return client.post('/workflow/chat',json={'query':query}).json()
    with ThreadPoolExecutor(max_workers=2) as executor:
        phone, audio = executor.map(request,['不要Apple，预算5000以内手机','推荐耳机'])
    assert phone['success'] and audio['success']
    assert all(p['category'] == '手机' and p['brand'] != 'Apple' for p in phone['response']['products'])
    assert all(p['category'] == '耳机' for p in audio['response']['products'])
    assert phone['trace']['request_id'] != audio['trace']['request_id']


def test_no_business_services_used(client, monkeypatch):
    import sqlite3, redis, redis.asyncio
    from langchain_openai import ChatOpenAI
    def denied(*args,**kwargs): pytest.fail('Real storage/LLM or legacy pipeline forbidden')
    async def denied_async(*args,**kwargs): pytest.fail('Real storage/LLM or legacy pipeline forbidden')
    with monkeypatch.context() as guard:
        guard.setattr(sqlite3,'connect',denied)
        guard.setattr(redis.Redis,'execute_command',denied)
        guard.setattr(redis.asyncio.Redis,'execute_command',denied_async)
        guard.setattr(ChatOpenAI,'ainvoke',denied_async)
        guard.setattr(main.supervisor,'recommend',denied_async)
        assert client.post('/workflow/chat',json={'query':'推荐手机'}).json()['success']


def test_one_app_and_unchanged_lifespan_startup_calls():
    tree = ast.parse(Path('main.py').read_text(encoding='utf-8'))
    calls = [n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)
             and n.func.id == 'FastAPI']
    assert len(calls) == 1
    # FastAPI wraps lifespan when routers are included; function identity is
    # not preserved even for the pre-existing orders/memory routers.
    bound = next(k.value for k in calls[0].keywords if k.arg == 'lifespan')
    assert isinstance(bound, ast.Name) and bound.id == 'lifespan'
