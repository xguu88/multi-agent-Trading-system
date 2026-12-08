"""Fake business ports, real isolated StateGraph; no real service clients."""
import asyncio
import ast
from pathlib import Path

import pytest

from models.schemas import (AgentResult, UserProfile, Product, ProductRecResult,
                            InventoryResult, MarketingCopyResult, StockState)
from models.workflow_execution_context import WorkflowExecutionContext
from orchestrator.business_agent_nodes import (BusinessAgentGraphState,
    ProductRetrievalNode, InventoryCheckNode, MarketingGenerationNode)
from orchestrator.query_graph_executor import QueryGraphExecutor
from orchestrator.workflow_context_nodes import (MemoryContextNode,
    ExperimentContextNode, ResponseContextNode)
from services.query_parser import QueryParser
from services.query_planner import QueryPlanner


def plan():
    return QueryPlanner().plan(QueryParser().parse('拍照手机，预算5000以内'))


def initial(context=None):
    value = plan()
    return BusinessAgentGraphState(intent=value.intent, plan=value,
        **({'context':context} if context is not None else {}))


class FakeAgent:
    def __init__(self, name, result, order=None):
        self.name, self.result, self.order = name, result, order
        self.calls = []
    async def run(self, **kwargs):
        self.calls.append(kwargs)
        if self.order is not None:
            self.order.append(self.name)
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


def ports(empty=False):
    order = []
    products = [] if empty else [
        Product(product_id='A', name='Synthetic A', category='手机', price=3000, stock=2, score=12),
        Product(product_id='B', name='Synthetic B', category='手机', price=4000, stock=0, score=9)]
    agents = [FakeAgent('product', ProductRecResult(products=products), order),
        FakeAgent('inventory', InventoryResult(available_products=[] if empty else ['A'],
            stock_states={} if empty else {
                'A':StockState(stock=2, status='confirmed_in_stock', source='database'),
                'B':StockState(stock=0, status='out_of_stock', source='database')}), order),
        FakeAgent('marketing', MarketingCopyResult(copies=[] if empty else [
            {'product_id':'A','copy':'Synthetic copy'}]), order)]
    return agents, order


async def product_state(agents, state=None):
    return await ProductRetrievalNode(agents[0]).execute(state or initial())


def test_product_node_returns_validated_result_view_and_context():
    profile = UserProfile(user_id='synthetic', preferred_categories=['手机'])
    context = WorkflowExecutionContext(user_profile=profile, strategy='value', top_k=3)
    agents, order = ports()
    state = initial(context)
    output = asyncio.run(product_state(agents, state))
    assert output.error is None and order == ['product']
    assert output.product_result['products'][0]['product_id'] == 'A'
    assert output.product_result['products'][0]['score'] == 12
    assert agents[0].calls[0] == {'query':state.intent.effective_query,
        'user_profile':profile,'strategy':'value','num_items':3}
    assert state.product_result is None and state.results == {}


def test_inventory_node_checks_exact_same_candidate_set():
    agents, _ = ports()
    async def run():
        return await InventoryCheckNode(agents[1]).execute(await product_state(agents))
    result = asyncio.run(run())
    assert [p.product_id for p in agents[1].calls[0]['products']] == ['A','B']
    assert result.inventory_result['available_products'] == ['A']
    assert result.inventory_result['stock_states']['B']['status'] == 'out_of_stock'


def test_marketing_node_receives_only_inventory_allowed_products():
    agents, order = ports()
    profile = UserProfile(user_id='synthetic')
    async def run():
        state = await product_state(agents, initial(WorkflowExecutionContext(user_profile=profile)))
        state = await InventoryCheckNode(agents[1]).execute(state)
        return await MarketingGenerationNode(agents[2]).execute(state)
    result = asyncio.run(run())
    assert order == ['product','inventory','marketing']
    assert [p.product_id for p in agents[2].calls[0]['products']] == ['A']
    assert agents[2].calls[0]['user_profile'] == profile
    assert result.marketing_result['copies'] == [{'product_id':'A','copy':'Synthetic copy'}]


def test_result_views_do_not_create_duplicate_channels_or_allow_mutation():
    agents, _ = ports()
    result = asyncio.run(product_state(agents))
    view = result.product_result
    view['products'].clear()
    assert len(result.product_result['products']) == 2
    assert 'product_result' not in result.model_dump()
    assert 'inventory_result' not in result.model_dump()
    assert 'marketing_result' not in result.model_dump()


@pytest.mark.parametrize('mode', [None,'agent','business'])
def test_executor_runs_business_nodes_and_retains_old_agent_mode(mode, monkeypatch):
    agents, order = ports()
    calls = []
    for cls, name in [(ProductRetrievalNode,'product'),(InventoryCheckNode,'inventory'),
                      (MarketingGenerationNode,'marketing')]:
        original = cls.execute
        async def observed(self, state, handler=original, label=name):
            calls.append(label)
            return await handler(self,state)
        monkeypatch.setattr(cls,'execute',observed)
    result = asyncio.run(QueryGraphExecutor(product_agent=agents[0], inventory_agent=agents[1],
        marketing_agent=agents[2], mode=mode).execute(plan()))
    assert calls == order == ['product','inventory','marketing']
    assert isinstance(result,BusinessAgentGraphState)
    assert result.current_step is None and result.error is None
    assert result.product_result and result.inventory_result and result.marketing_result
    assert not result.context.exposure_pending


def test_mock_mode_does_not_instantiate_business_nodes(monkeypatch):
    def denied(*args, **kwargs):
        pytest.fail('Business node constructed in mock mode')
    monkeypatch.setattr(ProductRetrievalNode,'__init__',denied)
    result = asyncio.run(QueryGraphExecutor().execute(plan()))
    assert result.results['products'] == 'PENDING_PRODUCT_RETRIEVAL'


@pytest.mark.parametrize('index,role,code', [(0,'product_rec','PRODUCT_AGENT_FAILED'),
    (1,'inventory','INVENTORY_AGENT_FAILED'),(2,'marketing_copy','MARKETING_AGENT_FAILED')])
def test_failure_terminates_graph_and_never_reexecutes_agent(index,role,code):
    agents, order = ports()
    agents[index].result = AgentResult(agent_name=role,success=False,error_code='FAKE_FAILURE')
    output = asyncio.run(QueryGraphExecutor(product_agent=agents[0], inventory_agent=agents[1],
        marketing_agent=agents[2], mode='business').execute(plan()))
    assert output.error == code and len(output.completed_steps) == index
    assert len(order) == index + 1
    assert all(not a.calls for a in agents[index+1:])
    key = ['product_result','inventory_result','marketing_result'][index]
    assert getattr(output,key)['_agent']['success'] is False
    assert getattr(output,key)['error_code'] == code


@pytest.mark.parametrize('index,code', [(0,'PRODUCT_AGENT_FAILED'),
    (1,'INVENTORY_AGENT_FAILED'),(2,'MARKETING_AGENT_FAILED')])
def test_agent_exception_becomes_explicit_failure_with_safe_diagnostics(index,code,capsys):
    agents, order = ports()
    agents[index].result = RuntimeError('PRIVATE_BUSINESS_SENTINEL')
    output = asyncio.run(QueryGraphExecutor(product_agent=agents[0],inventory_agent=agents[1],
        marketing_agent=agents[2],mode='business').execute(plan()))
    assert output.error == code and len(order) == index + 1
    assert 'PRIVATE_BUSINESS_SENTINEL' not in output.model_dump_json()
    logs = capsys.readouterr()
    assert 'PRIVATE_BUSINESS_SENTINEL' not in logs.out + logs.err


def test_empty_product_result_is_valid_no_match_not_service_failure():
    agents, order = ports(empty=True)
    output = asyncio.run(QueryGraphExecutor(product_agent=agents[0],inventory_agent=agents[1],
        marketing_agent=agents[2],mode='business').execute(plan()))
    assert output.error is None and order == ['product','inventory','marketing']
    assert output.product_result['products'] == []
    assert output.inventory_result['available_products'] == []
    assert output.marketing_result['copies'] == []
    assert agents[1].calls[0]['products'] == agents[2].calls[0]['products'] == []


def test_empty_allowed_set_does_not_resurrect_ranked_products():
    agents, _ = ports()
    agents[1].result = InventoryResult(available_products=[])
    agents[2].result = MarketingCopyResult(copies=[])
    result = asyncio.run(QueryGraphExecutor(product_agent=agents[0],inventory_agent=agents[1],
        marketing_agent=agents[2],mode='business').execute(plan()))
    assert result.error is None and agents[2].calls[0]['products'] == []


def test_missing_payload_is_not_confused_with_valid_empty_products():
    result = asyncio.run(ProductRetrievalNode(FakeAgent('product',
        AgentResult(agent_name='product_rec',data={}))).execute(initial()))
    assert result.error == 'PRODUCT_AGENT_FAILED'
    assert result.product_result['reason'] == 'invalid_agent_payload'


@pytest.mark.parametrize('node,code', [(ProductRetrievalNode,'PRODUCT_AGENT_FAILED'),
    (InventoryCheckNode,'INVENTORY_AGENT_FAILED'),(MarketingGenerationNode,'MARKETING_AGENT_FAILED')])
def test_missing_injection_has_explicit_error_no_implicit_agent_creation(node,code):
    agents, _ = ports()
    async def run():
        state = initial()
        if node is not ProductRetrievalNode:
            state = await product_state(agents,state)
        if node is MarketingGenerationNode:
            state = await InventoryCheckNode(agents[1]).execute(state)
        return await node().execute(state)
    assert asyncio.run(run()).error == code


def test_unknown_stock_not_accepted_as_available():
    agents, _ = ports()
    # The typed InventoryResult already rejects this. A generic result models
    # a malformed port response that must also fail at the node boundary.
    agents[1].result = AgentResult(agent_name='inventory', data={
        'available_products':['A'], 'stock_states':{
            'A':StockState(stock=None,status='unknown',source='unknown').model_dump()}})
    result = asyncio.run(QueryGraphExecutor(product_agent=agents[0],inventory_agent=agents[1],
        marketing_agent=agents[2],mode='business').execute(plan()))
    assert result.error == 'INVENTORY_AGENT_FAILED' and not agents[2].calls


def test_foreign_marketing_id_is_rejected():
    agents, _ = ports()
    agents[2].result = MarketingCopyResult(copies=[{'product_id':'B','copy':'Unallowed'}])
    result = asyncio.run(QueryGraphExecutor(product_agent=agents[0],inventory_agent=agents[1],
        marketing_agent=agents[2],mode='business').execute(plan()))
    assert result.error == 'MARKETING_AGENT_FAILED'


def test_cancellation_propagates():
    agents, _ = ports()
    agents[0].result = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(ProductRetrievalNode(agents[0]).execute(initial()))


def test_context_nodes_compose_with_business_nodes_without_persisting_exposure():
    from langgraph.graph import StateGraph, START, END
    profile = UserProfile(user_id='synthetic')
    class Memory:
        async def get_user_profile(self,state): return profile
    class Experiment:
        async def resolve_strategy(self,state): return 'value'
    agents, order = ports()
    graph = StateGraph(BusinessAgentGraphState)
    nodes = [('memory',MemoryContextNode(Memory())),('experiment',ExperimentContextNode(Experiment())),
        ('product',ProductRetrievalNode(agents[0])),('inventory',InventoryCheckNode(agents[1])),
        ('marketing',MarketingGenerationNode(agents[2])),('response',ResponseContextNode())]
    previous=START
    for name,node in nodes:
        graph.add_node(name,node)
        graph.add_edge(previous,name)
        previous=name
    graph.add_edge(previous,END)
    result = BusinessAgentGraphState.model_validate(asyncio.run(graph.compile().ainvoke(initial(
        WorkflowExecutionContext(top_k=3)).model_dump())))
    assert result.error is None and result.context.exposure_pending
    assert agents[0].calls[0]['user_profile'] == agents[2].calls[0]['user_profile'] == profile
    assert agents[0].calls[0]['strategy'] == 'value'
    assert agents[0].calls[0]['num_items'] == 3
    assert order == ['product','inventory','marketing']


def test_no_rag_storage_mcp_or_concrete_agent_imports():
    allowed = {'__future__','copy','typing','services.query_agent_adapter','query_graph_state'}
    tree = ast.parse(Path('orchestrator/business_agent_nodes.py').read_text(encoding='utf-8'))
    assert all(n.module in allowed for n in ast.walk(tree) if isinstance(n,ast.ImportFrom))
    assert not any(isinstance(n,ast.Import) for n in ast.walk(tree))


def test_fake_graph_works_with_real_network_and_storage_forbidden(monkeypatch):
    import socket
    import sqlite3
    import redis
    import redis.asyncio
    def denied(*args,**kwargs): pytest.fail('Real service accessed')
    async def denied_async(*args,**kwargs): pytest.fail('Real Redis accessed')
    agents, _ = ports()
    async def run():
        # Limit patch to this running loop, before Windows socketpair teardown.
        with monkeypatch.context() as guard:
            guard.setattr(socket.socket,'connect',denied)
            guard.setattr(sqlite3,'connect',denied)
            guard.setattr(redis.Redis,'execute_command',denied)
            guard.setattr(redis.asyncio.Redis,'execute_command',denied_async)
            return await QueryGraphExecutor(product_agent=agents[0],inventory_agent=agents[1],
                marketing_agent=agents[2],mode='business').execute(plan())
    assert asyncio.run(run()).error is None
