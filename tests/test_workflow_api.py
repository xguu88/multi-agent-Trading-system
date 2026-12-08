"""Standalone FastAPI app with Fake/offline injected runtime; no production API."""
import asyncio
import ast
from pathlib import Path
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest

from models.schemas import Product, StockState, UserProfile
from models.workflow_execution_context import WorkflowExecutionContext
from models.workflow_response import WorkflowResponse
from models.workflow_api_schema import WorkflowChatRequest, WorkflowChatResponse
from routers.workflow_chat import create_workflow_chat_app
from services.query_workflow_service import QueryWorkflowService, WorkflowError
from services.workflow_api_service import WorkflowAPIService


def output():
    return WorkflowResponse(products=[Product(product_id='SYNTHETIC', name='Synthetic phone',
        category='手机', price=3000, stock=2)],
        marketing=[{'product_id':'SYNTHETIC','copy':'Synthetic copy'}],
        inventory_status={'SYNTHETIC':StockState(stock=2,status='degraded_in_stock',source='product_stock')},
        context=WorkflowExecutionContext(user_profile=UserProfile(user_id='PRIVATE_PROFILE_SENTINEL')))


def client_for(value=None):
    workflow = type('FakeWorkflow', (), {})()
    workflow.execute = AsyncMock(side_effect=value) if isinstance(value, BaseException) else AsyncMock(
        return_value=value if value is not None else output())
    app = create_workflow_chat_app(WorkflowAPIService(workflow))
    return TestClient(app), workflow


def test_normal_request_uses_injected_workflow_once():
    client, workflow = client_for()
    response = client.post('/workflow/chat', json={'query':'旅行拍照手机，预算5000以内','user_id':'synthetic'})
    assert response.status_code == 200
    body = response.json()
    assert body['success'] and body['error_code'] is None
    assert body['response']['products'][0]['product_id'] == 'SYNTHETIC'
    assert body['intent'] is body['plan'] is None
    workflow.execute.assert_awaited_once()
    request = workflow.execute.call_args.args[0]
    assert request.message == '旅行拍照手机，预算5000以内' and request.scene == 'search'
    assert request.user_id is None  # Client-provided label is not trusted identity.


def test_clarification_returns_question_without_empty_success():
    error = WorkflowError('WORKFLOW_NEEDS_CLARIFICATION', stage='QUERY',
        cause_code='QUERY_NEEDS_CLARIFICATION', clarification_question='请分别说明单商品预算。')
    client, workflow = client_for(error)
    response = client.post('/workflow/chat', json={'query':'手机和耳机各一个，总预算5000'})
    assert response.status_code == 200
    body = response.json()
    assert not body['success'] and body['status'] == 'clarification'
    assert body['needs_clarification'] and body['clarification_question']
    assert body['error_code'] == 'QUERY_ERROR' and body['response'] is None
    workflow.execute.assert_awaited_once()


@pytest.mark.parametrize('payload', [{'query':''}, {'query':'   '}, {'query':'x'*2001},
    {'query':1}, {}, {'query':'推荐手机','user_id':' '}, {'query':'推荐手机','user_id':123},
    {'query':'推荐手机','context':{'password':'PRIVATE_CONTEXT_SENTINEL'}}])
def test_invalid_request_rejected_without_workflow(payload):
    client, workflow = client_for()
    response = client.post('/workflow/chat', json=payload)
    assert response.status_code == 422
    body = response.json()
    assert not body['success'] and body['error_code'] == 'QUERY_ERROR'
    assert body['response'] is body['intent'] is body['plan'] is None
    assert 'PRIVATE_' not in response.text
    workflow.execute.assert_not_awaited()


def test_2000_character_query_preserved():
    client, workflow = client_for()
    query = 'x'*1994 + '手机5000'
    assert len(query) == 2000
    assert client.post('/workflow/chat', json={'query':query}).status_code == 200
    assert workflow.execute.call_args.args[0].message == query


@pytest.mark.parametrize('stage,cause,expected', [('QUERY','QUERY_PARSE_FAILED','QUERY_ERROR'),
    ('PLAN','PLAN_GENERATION_FAILED','PLANNER_ERROR'), ('GRAPH',None,'WORKFLOW_ERROR'),
    ('GRAPH','INVENTORY_AGENT_FAILED','AGENT_ERROR'),
    ('GRAPH','PRODUCT_AGENT_FAILED','AGENT_ERROR'), ('GRAPH','MARKETING_AGENT_FAILED','AGENT_ERROR')])
def test_known_workflow_failure_envelope(stage, cause, expected):
    error = WorkflowError('WORKFLOW_GRAPH_FAILED', stage=stage, cause_code=cause)
    error.__cause__ = RuntimeError('PRIVATE_EXCEPTION_SENTINEL')
    client, workflow = client_for(error)
    response = client.post('/workflow/chat', json={'query':'推荐手机'})
    assert response.status_code == 503
    assert response.json()['error_code'] == expected and not response.json()['success']
    assert 'PRIVATE_' not in response.text
    workflow.execute.assert_awaited_once()


def test_unknown_program_error_is_not_swallowed():
    client, _ = client_for(RuntimeError('Synthetic bug'))
    with pytest.raises(RuntimeError, match='Synthetic bug'):
        client.post('/workflow/chat', json={'query':'推荐手机'})


def test_invalid_upstream_contract_not_an_empty_recommendation():
    client, _ = client_for({'products':[]})
    with pytest.raises(TypeError, match='WORKFLOW_API_INVALID_RUNTIME_RESPONSE'):
        client.post('/workflow/chat', json={'query':'推荐手机'})


def test_internal_profile_and_context_not_exposed():
    client, _ = client_for()
    response = client.post('/workflow/chat', json={'query':'推荐手机'})
    assert 'PRIVATE_PROFILE_SENTINEL' not in response.text
    assert 'context' not in response.json()['response']
    assert 'memory_status' not in response.json()['response']


def test_response_model_roundtrip_and_openapi():
    client, _ = client_for()
    response = client.post('/workflow/chat', json={'query':'推荐手机'})
    assert WorkflowChatResponse.model_validate_json(response.text).success
    operation = client.get('/openapi.json').json()['paths']['/workflow/chat']['post']
    assert operation['responses']['200']['content']['application/json']['schema']['$ref'].endswith('/WorkflowChatResponse')
    assert {'422','503'} <= set(operation['responses'])
    assert '/api/v1/recommend' not in client.get('/openapi.json').json()['paths']


def test_schema_rejects_false_success():
    with pytest.raises(ValidationError):
        WorkflowChatResponse(success=True,status='success',response=None)


def test_missing_dependency_fails_closed_without_construction():
    client = TestClient(create_workflow_chat_app())
    response = client.post('/workflow/chat', json={'query':'推荐手机'})
    assert response.status_code == 503 and response.json()['error_code'] == 'WORKFLOW_ERROR'


def test_private_memory_runtime_cannot_be_injected():
    runtime = QueryWorkflowService(query_agent=object(),planner_agent=object(),
        graph_executor=object(),memory_reader=object())
    with pytest.raises(ValueError, match='WORKFLOW_API_PRIVATE_CONTEXT_UNSUPPORTED'):
        WorkflowAPIService(runtime)


def test_real_offline_workflow_over_http_without_services(monkeypatch):
    import sqlite3
    import redis
    import redis.asyncio
    from langchain_openai import ChatOpenAI
    from scripts.run_workflow_demo import offline_dependencies
    from orchestrator.query_graph_executor import QueryGraphExecutor
    def denied(*args,**kwargs): pytest.fail('Real service prohibited')
    async def denied_async(*args,**kwargs): pytest.fail('Real service prohibited')
    with monkeypatch.context() as guard:
        guard.setattr(sqlite3,'connect',denied)
        guard.setattr(redis.Redis,'execute_command',denied)
        guard.setattr(redis.asyncio.Redis,'execute_command',denied_async)
        guard.setattr(ChatOpenAI,'ainvoke',denied_async)
        dependencies = offline_dependencies()  # Composition root is outside API.
        graph = QueryGraphExecutor(mode='business', product_agent=dependencies['product_agent'],
            inventory_agent=dependencies['inventory_agent'], marketing_agent=dependencies['marketing_agent'])
        runtime = QueryWorkflowService(query_agent=dependencies['query_agent'],
            planner_agent=dependencies['planner_agent'], graph_executor=graph)
        client = TestClient(create_workflow_chat_app(WorkflowAPIService(runtime)))
        body = client.post('/workflow/chat',json={'query':'不要Apple，预算5000以内手机'}).json()
        assert body['success'] and body['response']['products']
        assert all(p['brand'] != 'Apple' and p['price'] <= 5000 for p in body['response']['products'])
        clarification = client.post('/workflow/chat',json={'query':'手机和耳机各一个，总预算5000'}).json()
        assert clarification['needs_clarification'] and not clarification['success']


def test_api_modules_have_no_agent_graph_storage_construction():
    paths = ['routers/workflow_chat.py','services/workflow_api_service.py','models/workflow_api_schema.py']
    forbidden = ('agents', 'services.query_parser', 'services.query_planner', 'orchestrator.query_graph_executor',
        'redis', 'sqlalchemy', 'services.memory', 'services.order', 'services.mcp')
    for path in paths:
        tree = ast.parse(Path(path).read_text(encoding='utf-8'))
        assert not any(isinstance(n,ast.ImportFrom) and n.module and n.module.startswith(forbidden)
                       for n in ast.walk(tree))
