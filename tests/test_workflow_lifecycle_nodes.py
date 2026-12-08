"""Lifecycle contracts: Fake readers/event builders/Agents, no persistent writes."""
import asyncio
import ast
from pathlib import Path

import pytest
from pydantic import ValidationError
from langgraph.graph import StateGraph, START, END

from models.schemas import (AgentResult, UserProfile, Product, ProductRecResult,
    InventoryResult, MarketingCopyResult, StockState, RecommendationResponse)
from models.workflow_execution_context import WorkflowExecutionContext
from models.workflow_response import WorkflowResponse, MemoryUpdateEvent
from orchestrator.business_agent_nodes import (BusinessAgentGraphState,
    ProductRetrievalNode, InventoryCheckNode, MarketingGenerationNode)
from orchestrator.query_graph_state import QueryGraphState
from orchestrator.query_graph_executor import QueryGraphExecutor
from orchestrator.workflow_context_nodes import ResponseContextNode
from orchestrator.workflow_lifecycle_nodes import (MemoryLoadNode, MemoryUpdateNode,
    ResponseBuildNode, WorkflowLifecycleError)
from services.query_parser import QueryParser
from services.query_planner import QueryPlanner


def initial(homepage=False, **context):
    context = WorkflowExecutionContext(scene='homepage' if homepage else 'search', **context)
    plan = QueryPlanner().plan(context=context) if homepage else QueryPlanner().plan(
        QueryParser().parse('拍照手机，预算5000以内'))
    return BusinessAgentGraphState(intent=plan.intent, plan=plan, context=context)


class FakeReader:
    def __init__(self, profile):
        self.profile, self.calls = profile, 0
    async def get_user_profile(self, state):
        self.calls += 1
        if isinstance(self.profile, BaseException):
            raise self.profile
        return self.profile


class FakeWriter:
    def __init__(self):
        self.builds = []
        self.writes = 0
    def build_update_event(self, event):
        self.builds.append(event)
        return event
    def write(self, *args):
        self.writes += 1
        pytest.fail('Real persistence prohibited')
    save = write


class FakeAgent:
    def __init__(self, result): self.result = result
    async def run(self, **kwargs): return self.result


def ports(empty=False):
    rows = [] if empty else [
        Product(product_id='A',name='Synthetic A',category='手机',price=3000,stock=2,score=15),
        Product(product_id='B',name='Synthetic B',category='手机',price=4000,stock=0,score=8)]
    return [FakeAgent(ProductRecResult(products=rows)),
        FakeAgent(InventoryResult(available_products=[] if empty else ['A'],stock_states={} if empty else {
            'A':StockState(stock=2,status='confirmed_in_stock',source='database'),
            'B':StockState(stock=0,status='out_of_stock',source='database')})),
        FakeAgent(MarketingCopyResult(copies=[] if empty else [{'product_id':'A','copy':'Synthetic'}]))]


async def completed(state=None, empty=False):
    state = state or initial(strategy='value',top_k=3)
    agents = ports(empty)
    return await QueryGraphExecutor(product_agent=agents[0],inventory_agent=agents[1],
        marketing_agent=agents[2],mode='business').execute(state.plan,context=state.context)


def test_old_state_without_new_lifecycle_fields_remains_valid():
    state = initial()
    payload = state.model_dump()
    for name in ('response','memory_load_status','memory_update_pending','memory_update_event'):
        del payload[name]
    output = BusinessAgentGraphState.model_validate(payload)
    assert output.response is None and output.memory_load_status == 'NOT_LOADED'
    assert not output.memory_update_pending and output.memory_update_event is None


def test_memory_reader_injection_and_loaded_status():
    profile = UserProfile(user_id='synthetic',preferred_categories=['手机'])
    reader = FakeReader(profile)
    state = initial(strategy='value',top_k=3)
    output = asyncio.run(MemoryLoadNode(reader).execute(state))
    assert reader.calls == 1 and output.user_profile == profile
    assert output.memory_load_status == 'LOADED'
    assert output.strategy == 'value' and output.top_k == 3
    assert state.memory_load_status == 'NOT_LOADED' and state.user_profile is None


def test_absent_memory_does_not_fabricate_profile():
    output = asyncio.run(MemoryLoadNode().execute(initial()))
    assert output.user_profile is None and output.memory_load_status == 'NO_MEMORY'


def test_empty_read_is_distinguished_from_no_reader():
    output = asyncio.run(MemoryLoadNode(FakeReader(None)).execute(initial()))
    assert output.user_profile is None and output.memory_load_status == 'COLD_START'


def test_reader_unknown_exception_and_cancellation_propagate():
    error = RuntimeError('Synthetic reader failure')
    with pytest.raises(RuntimeError) as caught:
        asyncio.run(MemoryLoadNode(FakeReader(error)).execute(initial()))
    assert caught.value is error
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(MemoryLoadNode(FakeReader(asyncio.CancelledError())).execute(initial()))


def test_response_reuses_inventory_allowed_selection_and_scores():
    async def run():
        state = await completed()
        return state, await ResponseBuildNode().execute(state)
    original, output = asyncio.run(run())
    response = output.response
    assert isinstance(response,WorkflowResponse)
    assert [p.product_id for p in response.products] == ['A']
    assert response.products[0].score == 15
    assert response.inventory_status['A'].status == 'confirmed_in_stock'
    assert response.marketing[0].product_id == 'A'
    assert response.marketing_content == response.marketing
    assert response.strategy == 'value' and response.context == original.context
    assert original.response is None


def test_memory_update_only_builds_pending_event_never_writes():
    writer = FakeWriter()
    async def run():
        state = await completed()
        output = await MemoryUpdateNode(writer).execute(state)
        again = await MemoryUpdateNode(writer).execute(output)
        return state, output, again
    original, output, again = asyncio.run(run())
    assert output.memory_update_pending
    assert output.memory_update_event.product_ids == ['A']
    assert output.memory_update_event.query == original.intent.effective_query
    assert len(writer.builds) == 1 and writer.writes == 0
    assert output == again and not original.memory_update_pending


def test_update_without_writer_is_still_only_a_proposal():
    async def run(): return await MemoryUpdateNode().execute(await completed())
    state = asyncio.run(run())
    assert state.memory_update_pending and state.memory_update_event.event_type == 'recommendation_summary'
    assert 'user_id' not in state.memory_update_event.model_dump()
    assert 'session_id' not in state.memory_update_event.model_dump()


def test_builder_unknown_exception_keeps_original_and_state_unchanged():
    error = RuntimeError('Synthetic builder failure')
    class Broken:
        def build_update_event(self,event): raise error
    state = asyncio.run(completed())
    with pytest.raises(RuntimeError) as caught:
        asyncio.run(MemoryUpdateNode(Broken()).execute(state))
    assert caught.value is error and not state.memory_update_pending


def test_store_with_only_write_is_never_called():
    class WriteOnly:
        def write(self,*args): pytest.fail('Write called')
    state = asyncio.run(completed())
    with pytest.raises(AttributeError):
        asyncio.run(MemoryUpdateNode(WriteOnly()).execute(state))
    assert not state.memory_update_pending


@pytest.mark.parametrize('bad', [None,{},'event'])
def test_bad_builder_response_is_rejected(bad):
    class Bad:
        def build_update_event(self,event): return bad
    with pytest.raises(WorkflowLifecycleError) as caught:
        asyncio.run(MemoryUpdateNode(Bad()).execute(asyncio.run(completed())))
    assert caught.value.code == 'WORKFLOW_MEMORY_EVENT_INVALID'


def test_builder_cannot_change_summary_facts():
    class Changed:
        def build_update_event(self,event): return event.model_copy(update={'product_ids':['B']})
    with pytest.raises(WorkflowLifecycleError) as caught:
        asyncio.run(MemoryUpdateNode(Changed()).execute(asyncio.run(completed())))
    assert caught.value.code == 'WORKFLOW_MEMORY_EVENT_CHANGED'


def test_response_update_order_preserves_consistency_and_roundtrips():
    async def run():
        state = await completed()
        state = await ResponseContextNode().execute(state)
        state = await ResponseBuildNode().execute(state)
        state = await MemoryUpdateNode().execute(state)
        return await ResponseBuildNode().execute(state)
    state = asyncio.run(run())
    assert state.response.exposure_pending and state.response.memory_status == 'UPDATE_PENDING'
    assert BusinessAgentGraphState.model_validate_json(state.model_dump_json()) == state


@pytest.mark.parametrize('node', [MemoryUpdateNode,ResponseBuildNode])
def test_failed_agent_cannot_produce_normal_response_or_memory_proposal(node):
    state = asyncio.run(QueryGraphExecutor(mode='business').execute(initial().plan))
    with pytest.raises(WorkflowLifecycleError) as caught:
        asyncio.run(node().execute(state))
    assert caught.value.code == 'WORKFLOW_LIFECYCLE_AGENT_FAILED'
    assert caught.value.agent_error_code == 'PRODUCT_AGENT_FAILED'
    assert state.response is None and not state.memory_update_pending


@pytest.mark.parametrize('node', [MemoryUpdateNode,ResponseBuildNode])
def test_incomplete_graph_cannot_run_final_nodes(node):
    with pytest.raises(WorkflowLifecycleError) as caught:
        asyncio.run(node().execute(initial()))
    assert caught.value.code == 'WORKFLOW_LIFECYCLE_INCOMPLETE'


def test_mock_markers_are_not_business_facts():
    state = asyncio.run(QueryGraphExecutor().execute(initial().plan))
    with pytest.raises(WorkflowLifecycleError) as caught:
        asyncio.run(ResponseBuildNode().execute(state))
    assert caught.value.code == 'WORKFLOW_LIFECYCLE_BUSINESS_STATE_REQUIRED'


def test_empty_products_yield_valid_empty_response_and_event():
    async def run():
        state = await completed(empty=True)
        state = await MemoryUpdateNode().execute(state)
        return await ResponseBuildNode().execute(state)
    output = asyncio.run(run())
    assert output.response.products == output.response.marketing == []
    assert output.response.inventory_status == {}
    assert output.memory_update_event.product_ids == []


def test_legacy_id_only_inventory_is_never_described_as_confirmed():
    agents = ports()
    agents[1].result = InventoryResult(available_products=['A'])
    async def run():
        state = await QueryGraphExecutor(product_agent=agents[0],inventory_agent=agents[1],
            marketing_agent=agents[2]).execute(initial().plan)
        return ResponseBuildNode().build(state)
    response = asyncio.run(run())
    assert response.inventory_status['A'].status == 'unknown'
    assert response.inventory_status['A'].stock is None


def test_response_schema_rejects_mismatched_product_and_marketing_ids():
    response = ResponseBuildNode().build(asyncio.run(completed()))
    payload = response.model_dump()
    payload['marketing'] = [{'product_id':'B','copy':'Foreign'}]
    with pytest.raises(ValidationError): WorkflowResponse.model_validate(payload)


def test_new_context_and_response_never_expand_existing_http_dto():
    state = initial(user_profile=UserProfile(user_id='synthetic',recent_views=['PRIVATE_HISTORY_SENTINEL']))
    async def run(): return await ResponseBuildNode().execute(await completed(state))
    output = asyncio.run(run())
    public = RecommendationResponse(request_id='synthetic',user_id='synthetic',agent_results={
        'lifecycle':AgentResult(agent_name='lifecycle',data={'workflow_response':output.response.model_dump()})})
    assert 'PRIVATE_HISTORY_SENTINEL' not in public.model_dump_json()
    assert 'workflow_response' not in public.model_dump_json()
    assert 'response' not in RecommendationResponse.model_fields


@pytest.mark.parametrize('changes', [{'memory_update_pending':True},
    {'memory_load_status':'UPDATE_PENDING'}, {'memory_update_pending':1}])
def test_state_lifecycle_schema_enforces_pending_contract(changes):
    with pytest.raises(ValidationError):
        BusinessAgentGraphState.model_validate({**initial().model_dump(),**changes})


@pytest.mark.parametrize('homepage', [False,True])
def test_isolated_full_graph_homepage_and_search(homepage):
    writer = FakeWriter()
    reader = FakeReader(UserProfile(user_id='synthetic'))
    agents = ports()
    graph = StateGraph(BusinessAgentGraphState)
    nodes = [('load',MemoryLoadNode(reader)),('product',ProductRetrievalNode(agents[0])),
        ('inventory',InventoryCheckNode(agents[1])),('marketing',MarketingGenerationNode(agents[2])),
        ('exposure_placeholder',ResponseContextNode()),('pending_update',MemoryUpdateNode(writer)),
        ('response',ResponseBuildNode())]
    previous = START
    for name,node in nodes:
        graph.add_node(name,node)
        graph.add_edge(previous,name)
        previous=name
    graph.add_edge(previous,END)
    result = asyncio.run(graph.compile().ainvoke(initial(homepage,top_k=3,strategy='value').model_dump()))
    state = BusinessAgentGraphState.model_validate(result)
    assert state.response.products[0].product_id == 'A'
    assert state.response.context.user_profile.user_id == 'synthetic'
    assert state.response.memory_status == 'UPDATE_PENDING' and state.response.exposure_pending
    assert state.memory_load_status == 'LOADED' and writer.writes == 0
    assert state.memory_update_event.query == ('homepage' if homepage else '拍照手机，预算5000以内')


def test_no_storage_redis_llm_or_real_writer_imports():
    allowed = {'__future__','typing','uuid','pydantic','models.schemas','models.workflow_response',
        'services.query_agent_adapter','services.recommendation_validation','query_graph_state','workflow_context_nodes'}
    tree = ast.parse(Path('orchestrator/workflow_lifecycle_nodes.py').read_text(encoding='utf-8'))
    assert all(n.module in allowed for n in ast.walk(tree) if isinstance(n,ast.ImportFrom))
    assert not any(isinstance(n,ast.Import) for n in ast.walk(tree))


def test_lifecycle_works_with_real_network_and_storage_forbidden(monkeypatch):
    import socket, sqlite3, redis, redis.asyncio
    def denied(*args,**kwargs): pytest.fail('Real service accessed')
    async def denied_async(*args,**kwargs): pytest.fail('Real Redis accessed')
    async def run():
        # The loop exists before guard and remains usable after local restoration.
        with monkeypatch.context() as guard:
            guard.setattr(socket.socket,'connect',denied)
            guard.setattr(sqlite3,'connect',denied)
            guard.setattr(redis.Redis,'execute_command',denied)
            guard.setattr(redis.asyncio.Redis,'execute_command',denied_async)
            state = await MemoryLoadNode().execute(initial())
            state = await completed(state)
            state = await MemoryUpdateNode(FakeWriter()).execute(state)
            return await ResponseBuildNode().execute(state)
    assert asyncio.run(run()).response.products[0].product_id == 'A'
