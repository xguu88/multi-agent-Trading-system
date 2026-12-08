"""Request-local Trace observes existing offline dependencies, never re-runs."""
import asyncio
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient
import pytest

from models.schemas import AgentResult
from models.workflow_api_schema import WorkflowChatRequest
from models.workflow_response import WorkflowResponse
from models.workflow_trace import WorkflowTrace
from orchestrator.query_graph_executor import QueryGraphExecutor
from routers.workflow_chat import create_workflow_chat_app
from scripts.run_workflow_demo import offline_dependencies
from services.query_workflow_service import QueryWorkflowService, WorkflowError
from services.workflow_api_service import WorkflowAPIService
from services.workflow_trace_collector import WorkflowTraceCollector


def api_service(**overrides):
    dependencies = offline_dependencies()
    dependencies.update(overrides)
    graph = QueryGraphExecutor(mode='business', product_agent=dependencies['product_agent'],
        inventory_agent=dependencies['inventory_agent'], marketing_agent=dependencies['marketing_agent'])
    runtime = QueryWorkflowService(query_agent=dependencies['query_agent'],
        planner_agent=dependencies['planner_agent'], graph_executor=graph)
    return WorkflowAPIService(runtime), runtime, dependencies


def statuses(trace):
    return {node.node:node.status for node in trace.node_status}


def test_normal_trace_and_api_response():
    service, runtime, deps = api_service()
    client = TestClient(create_workflow_chat_app(service))
    body = client.post('/workflow/chat', json={'query':'旅行拍照手机，预算5000以内'}).json()
    trace = WorkflowTrace.model_validate_json(__import__('json').dumps(body['trace']))
    assert body['success'] and trace.status == 'success' and trace.error_stage is None
    assert trace.observation_scope == 'agent_boundaries_and_graph_completion'
    assert trace.intent_summary.categories_count == 1
    assert trace.intent_summary.positive_features_count == 1 and trace.intent_summary.has_price_max
    assert [step.value for step in trace.plan_steps] == [
        'PRODUCT_RETRIEVAL','INVENTORY_CHECK','MARKETING_GENERATION']
    assert all(value == 'SUCCESS' for value in statuses(trace).values())
    assert trace.latency_ms >= 0
    # Original dependencies and Graph are not mutated by instrumentation.
    assert runtime.query_agent is deps['query_agent'] and runtime.graph_executor.agents[0] is deps['product_agent']


@pytest.mark.parametrize('role,key,failed', [('product_rec','product_agent','PRODUCT_RETRIEVAL'),
    ('inventory','inventory_agent','INVENTORY_CHECK'), ('marketing_copy','marketing_agent','MARKETING_GENERATION')])
def test_agent_failure_trace(role,key,failed):
    port = type('Port', (), {})()
    port.run = AsyncMock(return_value=AgentResult(agent_name=role,success=False,
        error_code='PRIVATE_ERROR_SENTINEL',data={'prompt':'PRIVATE_PROMPT_SENTINEL'}))
    service, _, _ = api_service(**{key:port})
    output = asyncio.run(service.chat(WorkflowChatRequest(query='推荐手机')))
    assert output.error_code == 'AGENT_ERROR'
    assert output.trace.status == 'failure' and output.trace.error_stage == 'AGENT'
    assert statuses(output.trace)[failed] == 'FAILED'
    if failed == 'PRODUCT_RETRIEVAL':
        assert statuses(output.trace)['INVENTORY_CHECK'] == 'NOT_RUN'
    if failed != 'MARKETING_GENERATION':
        assert statuses(output.trace)['MARKETING_GENERATION'] == 'NOT_RUN'
    assert 'PRIVATE_' not in output.trace.model_dump_json()
    port.run.assert_awaited_once()


def test_planner_failure_trace():
    planner = type('Port', (), {})()
    planner.run = AsyncMock(return_value=AgentResult(agent_name='planner',success=False,
        error_code='PLAN_GENERATION_FAILED'))
    service, _, _ = api_service(planner_agent=planner)
    output = asyncio.run(service.chat(WorkflowChatRequest(query='推荐手机')))
    assert output.error_code == 'PLANNER_ERROR' and output.trace.error_stage == 'PLANNER'
    assert statuses(output.trace)['PLANNER'] == 'FAILED'
    assert 'GRAPH' not in statuses(output.trace) and output.trace.plan_steps == []
    planner.run.assert_awaited_once()


def test_query_failure_trace():
    query = type('Port', (), {})()
    query.run = AsyncMock(return_value=AgentResult(agent_name='user_query',success=False,error_code='QUERY_PARSE_FAILED'))
    service, _, _ = api_service(query_agent=query)
    output = asyncio.run(service.chat(WorkflowChatRequest(query='推荐手机')))
    assert output.trace.error_stage == 'QUERY' and statuses(output.trace)['QUERY'] == 'FAILED'
    assert 'PLANNER' not in statuses(output.trace)


def test_clarification_has_trace_and_no_plan_or_graph_execution():
    service, _, _ = api_service()
    output = asyncio.run(service.chat(WorkflowChatRequest(query='手机和耳机各一个，总预算5000')))
    assert output.status == output.trace.status == 'clarification'
    assert output.trace.intent_summary.needs_clarification and output.trace.error_stage == 'QUERY'
    assert statuses(output.trace)['QUERY'] == 'CLARIFICATION'
    assert output.trace.plan_steps == [] and 'GRAPH' not in statuses(output.trace)


def test_free_text_intent_values_and_raw_data_are_not_retained():
    from models.query_intent_schema import ValidatedUserIntent
    collector = WorkflowTraceCollector()
    intent = ValidatedUserIntent(raw_query='PRIVATE_QUERY_SENTINEL',effective_query='PRIVATE_QUERY_SENTINEL',
        categories=['PRIVATE_CATEGORY_SENTINEL'],brands=['PRIVATE_BRAND_SENTINEL'],
        positive_features=['PRIVATE_FEATURE_SENTINEL'],occasion='PRIVATE_OCCASION_SENTINEL',
        confidence=1.,source='RULE')
    with collector.capture() as capture:
        capture.agent_result('QUERY', AgentResult(agent_name='user_query',success=True,
            data={'intent':intent,'prompt':'PRIVATE_PROMPT_SENTINEL','memory':'PRIVATE_MEMORY_SENTINEL',
                  'api_key':'PRIVATE_KEY_SENTINEL'}))
        capture.finish('success')
    text = capture.snapshot().model_dump_json()
    assert 'PRIVATE_' not in text and 'raw_query' not in text and 'api_key' not in text
    assert capture.summary.brands_count == 1 and collector.active() is None


def test_empty_trace():
    trace = WorkflowTrace()
    assert trace.status == 'empty' and trace.intent_summary is None
    assert trace.plan_steps == trace.node_status == []
    assert trace.latency_ms == 0 and trace.error_stage is None


def test_workflow_only_port_does_not_invent_intent_or_nodes():
    workflow = type('Port', (), {})()
    workflow.execute = AsyncMock(return_value=WorkflowResponse())
    service = WorkflowAPIService(workflow)
    output = asyncio.run(service.chat(WorkflowChatRequest(query='推荐手机')))
    assert output.trace.observation_scope == 'workflow_boundary'
    assert output.trace.intent_summary is None and output.trace.plan_steps == []
    assert statuses(output.trace) == {'WORKFLOW':'SUCCESS'}
    workflow.execute.assert_awaited_once()


def test_snapshot_is_detached_and_latency_is_measured():
    ticks = iter([1.,1.012])
    collector = WorkflowTraceCollector(clock=lambda:next(ticks))
    with collector.capture() as capture:
        capture.node('QUERY','START')
        capture.finish('success')
        first = capture.snapshot()
        capture.node('QUERY','SUCCESS')
    assert first.latency_ms == pytest.approx(12.)
    assert statuses(first)['QUERY'] == 'START'
    assert statuses(capture.snapshot())['QUERY'] == 'SUCCESS'


def test_concurrent_captures_do_not_mix_requests():
    collector = WorkflowTraceCollector()
    async def task(stage):
        with collector.capture() as capture:
            capture.node(stage,'START')
            await asyncio.sleep(0)
            capture.node(stage,'SUCCESS')
            capture.finish('success')
            return capture.snapshot()
    async def run(): return await asyncio.gather(task('QUERY'),task('PLANNER'))
    first, second = asyncio.run(run())
    assert first.request_id != second.request_id
    assert statuses(first) == {'QUERY':'SUCCESS'} and statuses(second) == {'PLANNER':'SUCCESS'}
    assert collector.active() is None


def test_unknown_exception_generates_local_failure_trace_and_propagates():
    collector = WorkflowTraceCollector()
    with pytest.raises(RuntimeError, match='Synthetic bug'):
        with collector.capture() as capture:
            capture.node('WORKFLOW','START')
            raise RuntimeError('Synthetic bug')
    assert capture.snapshot().status == 'failure' and capture.snapshot().error_stage == 'WORKFLOW'
    assert collector.active() is None


def test_http_invalid_input_trace_has_no_query(capsys):
    service, _, _ = api_service()
    client = TestClient(create_workflow_chat_app(service))
    response = client.post('/workflow/chat', json={'query':'PRIVATE_QUERY_SENTINEL'*100})
    assert response.status_code == 422
    assert response.json()['trace']['error_stage'] == 'QUERY'
    assert response.json()['trace']['node_status'] == []
    assert 'PRIVATE_QUERY_SENTINEL' not in response.text + capsys.readouterr().out


def test_missing_dependency_trace():
    response = TestClient(create_workflow_chat_app()).post('/workflow/chat',json={'query':'推荐手机'})
    assert response.status_code == 503
    assert response.json()['trace']['error_stage'] == 'WORKFLOW'


def test_observation_does_not_mutate_or_reexecute_agent():
    collector = WorkflowTraceCollector()
    result = AgentResult(agent_name='user_query',success=False,error_code='QUERY_PARSE_FAILED')
    query = type('Port', (), {})()
    query.run = AsyncMock(return_value=result)
    runtime = QueryWorkflowService(query_agent=query,planner_agent=object(),graph_executor=object())
    observed, scope = collector.instrument(runtime)
    async def execute():
        with collector.capture(scope=scope):
            with pytest.raises(WorkflowError):
                from models.workflow_request import WorkflowRequest
                await observed.execute(WorkflowRequest(message='推荐手机'))
    before = result.model_dump_json()
    asyncio.run(execute())
    assert result.model_dump_json() == before and runtime.query_agent is query
    query.run.assert_awaited_once()


def test_no_storage_or_llm_calls(monkeypatch):
    import sqlite3, redis, redis.asyncio
    from langchain_openai import ChatOpenAI
    def denied(*args,**kwargs): pytest.fail('Real service forbidden')
    async def denied_async(*args,**kwargs): pytest.fail('Real service forbidden')
    with monkeypatch.context() as guard:
        guard.setattr(sqlite3,'connect',denied)
        guard.setattr(redis.Redis,'execute_command',denied)
        guard.setattr(redis.asyncio.Redis,'execute_command',denied_async)
        guard.setattr(ChatOpenAI,'ainvoke',denied_async)
        service, _, _ = api_service()
        assert asyncio.run(service.chat(WorkflowChatRequest(query='推荐手机'))).trace.status == 'success'


def test_rejected_query_metadata_not_published():
    from models.query_intent_schema import ValidatedUserIntent
    query = type('Port', (), {})()
    query.run = AsyncMock(return_value=AgentResult(agent_name='user_query', data={'intent':
        ValidatedUserIntent(raw_query='推荐耳机',effective_query='推荐耳机',categories=['耳机'],confidence=1.,source='RULE')}))
    service, _, _ = api_service(query_agent=query)
    result = asyncio.run(service.chat(WorkflowChatRequest(query='推荐手机')))
    assert result.trace.error_stage == 'QUERY' and result.trace.intent_summary is None
    assert statuses(result.trace)['QUERY'] == 'FAILED'
    query.run.assert_awaited_once()


def test_rejected_plan_metadata_not_published():
    from models.query_intent_schema import ValidatedUserIntent
    from services.query_planner import QueryPlanner
    intent = ValidatedUserIntent(raw_query='推荐手机',effective_query='推荐手机',categories=['手机'],confidence=1.,source='RULE')
    plan = QueryPlanner().plan(intent).model_copy(update={'need_order':True})
    planner = type('Port', (), {})()
    planner.run = AsyncMock(return_value=AgentResult(agent_name='planner',data={'execution_plan':plan}))
    service, _, _ = api_service(planner_agent=planner)
    result = asyncio.run(service.chat(WorkflowChatRequest(query='推荐手机')))
    assert result.trace.error_stage == 'PLANNER' and result.trace.plan_steps == []
    assert 'PRODUCT_RETRIEVAL' not in statuses(result.trace)
    planner.run.assert_awaited_once()


def test_graph_exception_does_not_claim_unobserved_nodes_never_ran():
    dependencies = offline_dependencies()
    graph = type('Port', (), {})()
    graph.execute = AsyncMock(side_effect=RuntimeError('PRIVATE_GRAPH_SENTINEL'))
    runtime = QueryWorkflowService(query_agent=dependencies['query_agent'],
        planner_agent=dependencies['planner_agent'],graph_executor=graph)
    result = asyncio.run(WorkflowAPIService(runtime).chat(WorkflowChatRequest(query='推荐手机')))
    assert result.trace.error_stage == 'WORKFLOW' and statuses(result.trace)['GRAPH'] == 'FAILED'
    assert all(statuses(result.trace)[name] == 'UNKNOWN' for name in [
        'PRODUCT_RETRIEVAL','INVENTORY_CHECK','MARKETING_GENERATION'])
    assert 'PRIVATE_' not in result.trace.model_dump_json()
    graph.execute.assert_awaited_once()
