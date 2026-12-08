"""Unified runtime with real pure Query/Planner, Fake business ports and stores."""
import asyncio
import ast
import hashlib
from pathlib import Path

import pytest
from pydantic import ValidationError

from agents.user_query_agent import UserQueryAgent
from agents.planner_agent import PlannerAgent
from models.schemas import (AgentResult, UserProfile, Product, ProductRecResult,
    InventoryResult, MarketingCopyResult, StockState)
from models.workflow_request import WorkflowRequest
from models.workflow_response import WorkflowResponse
from orchestrator.query_graph_executor import QueryGraphExecutor
from services.query_workflow_service import QueryWorkflowService, WorkflowError


class RecordingAgent:
    def __init__(self, agent): self.agent, self.calls = agent, []
    async def run(self, **kwargs):
        self.calls.append(kwargs)
        return await self.agent.run(**kwargs)


class FakeAgent:
    def __init__(self, result): self.result, self.calls = result, []
    async def run(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.result, BaseException): raise self.result
        return self.result


class Reader:
    def __init__(self): self.calls = []
    async def get_user_profile(self, state):
        self.calls.append(state)
        return UserProfile(user_id=state.user_id or 'synthetic', preferred_categories=['手机'])


class Experiment:
    def __init__(self): self.calls = []
    async def resolve_strategy(self,state):
        self.calls.append(state)
        return 'value'


class Writer:
    def __init__(self): self.events = []
    def build_update_event(self,event):
        self.events.append(event)
        return event
    def write(self,*args): pytest.fail('Persistence forbidden')
    save = write


class RecordingGraph:
    def __init__(self, graph): self.graph, self.calls = graph, []
    async def execute(self, plan, *, context):
        self.calls.append((plan,context))
        return await self.graph.execute(plan, context=context)


def runtime(**overrides):
    query = RecordingAgent(UserQueryAgent())
    planner = RecordingAgent(PlannerAgent())
    products = [Product(product_id='A',name='Synthetic',category='手机',price=3000,stock=2,score=12)]
    business = [FakeAgent(ProductRecResult(products=products)),
        FakeAgent(InventoryResult(available_products=['A'],stock_states={
            'A':StockState(stock=2,status='confirmed_in_stock',source='database')})),
        FakeAgent(MarketingCopyResult(copies=[{'product_id':'A','copy':'Synthetic copy'}]))]
    graph = RecordingGraph(QueryGraphExecutor(product_agent=business[0],inventory_agent=business[1],
                                              marketing_agent=business[2],mode='business'))
    reader, experiment, writer = Reader(), Experiment(), Writer()
    deps = dict(query_agent=query,planner_agent=planner,graph_executor=graph,
                memory_reader=reader,experiment_resolver=experiment,memory_writer=writer)
    deps.update(overrides)
    return QueryWorkflowService(**deps), query, planner, graph, business, reader, experiment, writer


def request(**changes):
    return WorkflowRequest(message='拍照手机，预算5000以内',user_id='synthetic',top_k=3,**changes)


def test_complete_search_injected_agents_context_and_response():
    service, query, planner, graph, business, reader, experiment, writer = runtime()
    output = asyncio.run(service.execute(request()))
    assert isinstance(output, WorkflowResponse) and [p.product_id for p in output.products] == ['A']
    assert output.products[0].score == 12 and output.marketing[0].product_id == 'A'
    assert output.inventory_status['A'].stock == 2
    assert len(query.calls) == len(planner.calls) == len(graph.calls) == 1
    assert query.calls[0]['request'].message == request().message
    assert planner.calls[0]['query_result'].agent_name == 'user_query'
    assert reader.calls[0].user_id == 'synthetic'
    assert output.context.user_profile.user_id == 'synthetic'
    assert output.strategy == business[0].calls[0]['strategy'] == 'value'
    assert business[0].calls[0]['num_items'] == 3
    assert business[0].calls[0]['user_profile'] == business[2].calls[0]['user_profile']
    assert output.memory_status == 'UPDATE_PENDING' and output.exposure_pending
    assert writer.events[0].product_ids == ['A']


@pytest.mark.parametrize('message', ['', 'homepage', '   '])
def test_homepage_is_context_driven_and_never_fabricates_search_intent(message):
    service, query, planner, graph, business, *_ = runtime()
    output = asyncio.run(service.execute(WorkflowRequest(scene='homepage',message=message)))
    assert output.products and query.calls == []
    assert planner.calls[0]['context'].scene == 'homepage'
    assert graph.calls[0][0].intent.categories == []
    assert graph.calls[0][0].intent.raw_query == 'homepage'
    assert business[0].calls[0]['query'] == 'homepage'


def test_explicit_search_on_homepage_wins_over_cold_start_mode():
    service, query, planner, graph, *_ = runtime()
    asyncio.run(service.execute(request(scene='homepage')))
    assert len(query.calls) == 1 and 'query_result' in planner.calls[0]
    assert graph.calls[0][0].intent.categories == ['手机']


@pytest.mark.parametrize('stage,index,role,code', [('QUERY',None,'user_query','QUERY_PARSE_FAILED'),
    ('PLAN',None,'planner','PLAN_GENERATION_FAILED'),('GRAPH',0,'product_rec','PRODUCT_AGENT_FAILED'),
    ('GRAPH',1,'inventory','INVENTORY_AGENT_FAILED'),('GRAPH',2,'marketing_copy','MARKETING_AGENT_FAILED')])
def test_agent_failures_are_explicit_and_no_lifecycle_runs(stage,index,role,code):
    fake = FakeAgent(AgentResult(agent_name=role,success=False,error_code=code))
    changes = {'query_agent':fake} if stage == 'QUERY' else {'planner_agent':fake} if stage == 'PLAN' else {}
    service, _, _, graph, business, _, _, writer = runtime(**changes)
    if index is not None: business[index].result = fake.result
    with pytest.raises(WorkflowError) as caught: asyncio.run(service.execute(request()))
    assert caught.value.error_code == f'WORKFLOW_{stage}_FAILED'
    assert caught.value.success is False and caught.value.cause_code == code
    assert writer.events == []
    if index is not None: assert all(not a.calls for a in business[index+1:])
    else: assert not graph.calls


def test_clarification_never_runs_planner_business_or_writes():
    service, _, planner, graph, _, _, _, writer = runtime()
    with pytest.raises(WorkflowError) as caught:
        asyncio.run(service.execute(WorkflowRequest(message='手机和耳机各一个，总预算5000')))
    assert caught.value.code == 'WORKFLOW_NEEDS_CLARIFICATION'
    assert caught.value.clarification_question
    assert not planner.calls and not graph.calls and not writer.events


def test_graph_exception_retains_cause_without_raw_message_in_error():
    error = OSError('PRIVATE_GRAPH_SENTINEL')
    class BrokenGraph:
        async def execute(self,*args,**kwargs): raise error
    service, *_, writer = runtime(graph_executor=BrokenGraph())
    with pytest.raises(WorkflowError) as caught: asyncio.run(service.execute(request()))
    assert caught.value.code == 'WORKFLOW_GRAPH_FAILED'
    assert caught.value.__cause__ is error and 'PRIVATE_GRAPH_SENTINEL' not in str(caught.value)
    assert writer.events == []


def test_bad_graph_result_is_not_empty_success():
    class BadGraph:
        async def execute(self,*args,**kwargs): return {}
    service, *_ = runtime(graph_executor=BadGraph())
    with pytest.raises(WorkflowError) as caught: asyncio.run(service.execute(request()))
    assert caught.value.cause_code == 'INVALID_GRAPH_RESULT'


def test_wrong_user_profile_rejected_before_graph():
    class WrongReader:
        async def get_user_profile(self,state): return UserProfile(user_id='other-synthetic')
    service, _, _, graph, *_ = runtime(memory_reader=WrongReader())
    with pytest.raises(WorkflowError) as caught: asyncio.run(service.execute(request()))
    assert caught.value.code == 'WORKFLOW_CONTEXT_FAILED'
    assert caught.value.cause_code == 'MEMORY_USER_MISMATCH' and not graph.calls


def test_writer_failure_is_not_reported_as_saved_memory():
    class BadWriter:
        def build_update_event(self,event): return None
    service, *_ = runtime(memory_writer=BadWriter())
    with pytest.raises(WorkflowError) as caught: asyncio.run(service.execute(request()))
    assert caught.value.code == 'WORKFLOW_LIFECYCLE_FAILED'
    assert caught.value.cause_code == 'WORKFLOW_MEMORY_EVENT_INVALID'


def test_no_reader_or_resolver_has_no_fabricated_profile_or_strategy():
    service, _, _, _, business, *_ = runtime(memory_reader=None,experiment_resolver=None,memory_writer=None)
    output = asyncio.run(service.execute(WorkflowRequest(message='推荐手机')))
    assert output.context.user_profile is None and output.strategy is None
    assert business[0].calls[0]['num_items'] == 10
    assert output.memory_status == 'UPDATE_PENDING'  # proposal, NOT persistence success


def test_empty_valid_results_remain_empty_not_workflow_failure():
    service, _, _, _, business, *_ = runtime()
    business[0].result = ProductRecResult(products=[])
    business[1].result = InventoryResult(available_products=[])
    business[2].result = MarketingCopyResult(copies=[])
    output = asyncio.run(service.execute(request()))
    assert output.products == output.marketing == []


def test_cancellation_propagates_not_workflow_error():
    class CancelGraph:
        async def execute(self,*args,**kwargs): raise asyncio.CancelledError()
    service, *_ = runtime(graph_executor=CancelGraph())
    with pytest.raises(asyncio.CancelledError): asyncio.run(service.execute(request()))


@pytest.mark.parametrize('kwargs', [{'message':''},{'message':' '},{'message':'a'*2001},
    {'message':'推荐手机','top_k':0},{'message':'推荐手机','top_k':21},
    {'message':'推荐手机','top_k':True},{'message':'推荐手机','user_id':' '},
    {'message':'推荐手机','extra':1}])
def test_internal_request_schema_limits(kwargs):
    with pytest.raises(ValidationError): WorkflowRequest(**kwargs)


def test_constructed_invalid_request_revalidated_by_service():
    service, query, *_ = runtime()
    with pytest.raises(WorkflowError) as caught:
        asyncio.run(service.execute(WorkflowRequest.model_construct(message='a'*2001)))
    assert caught.value.code == 'WORKFLOW_REQUEST_INVALID' and not query.calls


def test_service_is_reusable_without_cross_request_context_leakage():
    service, *_, reader, experiment, writer = runtime()
    async def run():
        return await asyncio.gather(service.execute(WorkflowRequest(message='推荐手机',user_id='U001')),
                                    service.execute(WorkflowRequest(message='推荐手机',user_id='U002')))
    a,b = asyncio.run(run())
    assert a.context.user_profile.user_id == 'U001' and b.context.user_profile.user_id == 'U002'
    assert a.context is not b.context and len(writer.events) == 2
    assert writer.events[0].event_id != writer.events[1].event_id


def test_planner_agent_homepage_context_uses_existing_lifecycle():
    agent = PlannerAgent()
    from models.workflow_execution_context import WorkflowExecutionContext
    result = asyncio.run(agent.run(context=WorkflowExecutionContext(scene='homepage')))
    assert result.success and result.agent_name == 'planner'
    assert result.data['execution_plan'].homepage is True
    invalid = asyncio.run(agent.run(context=WorkflowExecutionContext(scene='search')))
    assert not invalid.success and invalid.error_code == 'PLAN_INVALID_INTENT'


def test_no_internal_agent_construction_or_concrete_agent_imports():
    tree = ast.parse(Path('services/query_workflow_service.py').read_text(encoding='utf-8'))
    assert not any(isinstance(n,ast.ImportFrom) and n.module and n.module.startswith('agents')
                   for n in ast.walk(tree))
    assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id.endswith('Agent')
                   for n in ast.walk(tree))


def test_supervisor_source_still_matches_pre_stage_baseline():
    assert hashlib.sha256(Path('orchestrator/supervisor.py').read_bytes()).hexdigest().upper() == (
        'EE13D0954F4D3F23445EBA332A0F5545DF86DC214EC80C96CD349810EDCF5919')


def test_fake_runtime_under_storage_and_network_guards(monkeypatch):
    import socket, sqlite3, redis, redis.asyncio
    def denied(*args,**kwargs): pytest.fail('Real service forbidden')
    async def denied_async(*args,**kwargs): pytest.fail('Real Redis forbidden')
    service, *_ = runtime()
    async def run():
        with monkeypatch.context() as guard:
            guard.setattr(socket.socket,'connect',denied)
            guard.setattr(sqlite3,'connect',denied)
            guard.setattr(redis.Redis,'execute_command',denied)
            guard.setattr(redis.asyncio.Redis,'execute_command',denied_async)
            return await service.execute(request())
    assert asyncio.run(run()).products[0].product_id == 'A'
