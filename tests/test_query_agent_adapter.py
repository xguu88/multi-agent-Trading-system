"""Injected Fake Agents only; no SDK clients, storage, HTTP or paid generation."""
import asyncio
import ast
from pathlib import Path

import pytest
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from models.schemas import AgentResult, Product, ProductRecResult, InventoryResult, MarketingCopyResult, StockState
from orchestrator.query_graph_state import QueryGraphState
from services.query_agent_adapter import QueryAgentAdapter, QueryAgentGraphState, QueryAdapterError
from services.query_parser import QueryParser
from services.query_planner import QueryPlanner


def initial():
    plan = QueryPlanner().plan(QueryParser().parse('拍照手机，预算5000以内'))
    return QueryGraphState(intent=plan.intent, plan=plan)


def products():
    return [Product(product_id='A', name='Synthetic phone A', category='手机', price=4000,
                    stock=2, tags=['拍照'], score=10),
            Product(product_id='B', name='Synthetic phone B', category='手机', price=4500,
                    stock=0, tags=['拍照'], score=8)]


class FakeAgent:
    def __init__(self, result, calls=None, name='agent'):
        self.result, self.calls, self.name = result, [], name
        self.order = calls
    async def run(self, **kwargs):
        self.calls.append(kwargs)
        if self.order is not None:
            self.order.append(self.name)
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


def adapter(order=None, **changes):
    options = dict(product_agent=FakeAgent(ProductRecResult(products=products()), order, 'product'),
        inventory_agent=FakeAgent(InventoryResult(available_products=['A'], stock_states={
            'A': StockState(stock=2, status='confirmed_in_stock', source='database'),
            'B': StockState(stock=0, status='out_of_stock', source='database')}), order, 'inventory'),
        marketing_agent=FakeAgent(MarketingCopyResult(copies=[{'product_id':'A', 'copy':'Synthetic copy'}]),
                                  order, 'marketing'))
    options.update(changes)
    return QueryAgentAdapter(**options)


def test_product_calls_injected_agent_and_maps_typed_result():
    a = adapter()
    state = initial()
    output = asyncio.run(a.execute_product_node(state))
    assert isinstance(output, QueryAgentGraphState) and isinstance(output, QueryGraphState)
    assert output.error is None and output.completed_steps == ['PRODUCT_RETRIEVAL']
    assert output.results['products']['products'][0]['product_id'] == 'A'
    assert a.product_agent.calls[0]['query'] == state.intent.effective_query
    assert a.product_agent.calls[0]['strategy'] is None
    assert state.results == {} and state.completed_steps == []


def test_inventory_uses_exact_same_candidate_ids():
    a = adapter()
    async def run():
        p = await a.execute_product_node(initial())
        return await a.execute_inventory_node(p)
    state = asyncio.run(run())
    assert [p.product_id for p in a.inventory_agent.calls[0]['products']] == ['A','B']
    assert state.results['inventory']['available_products'] == ['A']
    assert state.completed_steps == ['PRODUCT_RETRIEVAL','INVENTORY_CHECK']


def test_marketing_only_receives_inventory_allowed_candidates():
    a = adapter()
    async def run():
        p = await a.execute_product_node(initial())
        i = await a.execute_inventory_node(p)
        return await a.execute_marketing_node(i)
    state = asyncio.run(run())
    assert [p.product_id for p in a.marketing_agent.calls[0]['products']] == ['A']
    assert state.results['marketing']['copies'] == [{'product_id':'A','copy':'Synthetic copy'}]
    assert state.error is None


def test_actual_isolated_langgraph_with_three_adapters():
    order = []
    a = adapter(order)
    graph = StateGraph(QueryAgentGraphState)
    graph.add_node('product', a.product_retrieval_adapter)
    graph.add_node('inventory', a.inventory_check_adapter)
    graph.add_node('marketing', a.marketing_generation_adapter)
    graph.add_edge(START, 'product'); graph.add_edge('product','inventory')
    graph.add_edge('inventory','marketing'); graph.add_edge('marketing',END)
    raw = asyncio.run(graph.compile().ainvoke(initial().model_dump()))
    state = QueryAgentGraphState.model_validate(raw)
    assert order == ['product','inventory','marketing']
    assert state.completed_steps == ['PRODUCT_RETRIEVAL','INVENTORY_CHECK','MARKETING_GENERATION']


@pytest.mark.parametrize('role,code', [('product','PRODUCT_AGENT_FAILED'),
    ('inventory','INVENTORY_AGENT_FAILED'), ('marketing','MARKETING_AGENT_FAILED')])
def test_agent_failure_is_explicit_and_not_an_empty_result(role, code):
    a = adapter(**{role+'_agent':FakeAgent(AgentResult(agent_name={
        'product':'product_rec','inventory':'inventory','marketing':'marketing_copy'}[role],
        success=False, error='SENSITIVE_ERROR_SENTINEL'))})
    async def run():
        state = await a.execute_product_node(initial())
        state = await a.execute_inventory_node(state)
        return await a.execute_marketing_node(state)
    state = asyncio.run(run())
    key = {'product':'products','inventory':'inventory','marketing':'marketing'}[role]
    assert state.error == code and state.results[key]['_agent']['success'] is False
    assert state.results[key]['error_code'] == code
    assert 'SENSITIVE_ERROR_SENTINEL' not in state.model_dump_json()


@pytest.mark.parametrize('role,code', [('product','PRODUCT_AGENT_FAILED'),
    ('inventory','INVENTORY_AGENT_FAILED'), ('marketing','MARKETING_AGENT_FAILED')])
def test_missing_agent_has_a_clear_failure(role, code):
    a = adapter(**{role+'_agent':None})
    async def run():
        state = await a.execute_product_node(initial())
        state = await a.execute_inventory_node(state)
        return await a.execute_marketing_node(state)
    state = asyncio.run(run())
    assert state.error == code
    assert 'missing_agent' in state.model_dump_json()


def test_exception_is_sanitized_and_stops_followup_agents(capsys):
    a = adapter(product_agent=FakeAgent(RuntimeError('PRIVATE_EXCEPTION_SENTINEL')))
    async def run():
        state = await a.execute_product_node(initial())
        return await a.execute_inventory_node(state)
    state = asyncio.run(run())
    assert state.error == 'PRODUCT_AGENT_FAILED' and a.inventory_agent.calls == []
    assert 'PRIVATE_EXCEPTION_SENTINEL' not in state.model_dump_json()
    output = capsys.readouterr()
    assert 'PRIVATE_EXCEPTION_SENTINEL' not in output.out + output.err


@pytest.mark.parametrize('bad', [None, {}, 'products', AgentResult(agent_name='foreign')])
def test_invalid_agent_result_is_rejected(bad):
    state = asyncio.run(adapter(product_agent=FakeAgent(bad)).execute_product_node(initial()))
    assert state.error == 'PRODUCT_AGENT_FAILED'


def test_base_agent_result_data_payload_is_supported():
    fake = FakeAgent(AgentResult(agent_name='product_rec', data={
        'products':[p.model_dump() for p in products()], 'candidate_count':2}))
    state = asyncio.run(adapter(product_agent=fake).execute_product_node(initial()))
    assert state.error is None and state.results['products']['candidate_count'] == 2


def test_product_hard_constraints_not_relaxed_by_adapter():
    p = products()[0].model_copy(update={'price':6000.0})
    state = asyncio.run(adapter(product_agent=FakeAgent(ProductRecResult(products=[p]))).execute_product_node(initial()))
    assert state.error == 'PRODUCT_AGENT_FAILED'


def test_unknown_inventory_ids_do_not_reach_marketing():
    fake = FakeAgent(InventoryResult(available_products=['FOREIGN']))
    a = adapter(inventory_agent=fake)
    async def run():
        p = await a.execute_product_node(initial())
        i = await a.execute_inventory_node(p)
        return await a.execute_marketing_node(i)
    state = asyncio.run(run())
    assert state.error == 'INVENTORY_AGENT_FAILED' and a.marketing_agent.calls == []


def test_out_of_stock_is_not_failure_and_not_resurrected():
    a = adapter(inventory_agent=FakeAgent(InventoryResult(available_products=[])),
                marketing_agent=FakeAgent(MarketingCopyResult(copies=[])))
    async def run():
        p = await a.execute_product_node(initial())
        i = await a.execute_inventory_node(p)
        return await a.execute_marketing_node(i)
    state = asyncio.run(run())
    assert state.error is None and a.marketing_agent.calls[0]['products'] == []
    assert state.results['marketing']['copies'] == []


def test_unknown_stock_cannot_be_asserted_available():
    fake = FakeAgent(AgentResult(agent_name='inventory', data={'available_products':['A'],
        'stock_states':{'A':{'stock':None,'status':'unknown','source':'unknown'}}}))
    a = adapter(inventory_agent=fake)
    async def run():
        return await a.execute_inventory_node(await a.execute_product_node(initial()))
    assert asyncio.run(run()).error == 'INVENTORY_AGENT_FAILED'


def test_foreign_marketing_id_is_rejected():
    a = adapter(marketing_agent=FakeAgent(MarketingCopyResult(copies=[{'product_id':'B','copy':'Wrong item'}])))
    async def run():
        return await a.execute_marketing_node(await a.execute_inventory_node(await a.execute_product_node(initial())))
    assert asyncio.run(run()).error == 'MARKETING_AGENT_FAILED'


def test_out_of_order_call_does_not_invoke_agent():
    a = adapter()
    with pytest.raises(QueryAdapterError):
        asyncio.run(a.execute_inventory_node(initial()))
    assert a.inventory_agent.calls == []


def test_old_mock_state_and_executor_contract_is_not_weakened():
    state = asyncio.run(adapter().execute_product_node(initial()))
    with pytest.raises(ValidationError):
        QueryGraphState.model_validate(state.model_dump())
    malformed = state.model_dump()
    malformed['hidden'] = 'data'
    with pytest.raises(ValidationError):
        QueryAgentGraphState.model_validate(malformed)


def test_failure_stops_langgraph_on_error():
    a = adapter(product_agent=FakeAgent(AgentResult(agent_name='product_rec',success=False)))
    graph = StateGraph(QueryAgentGraphState)
    graph.add_node('product',a.product_retrieval_adapter)
    graph.add_node('inventory',a.inventory_check_adapter)
    graph.add_edge(START,'product')
    graph.add_conditional_edges('product',lambda s: END if s.error else 'inventory')
    graph.add_edge('inventory',END)
    state = QueryAgentGraphState.model_validate(asyncio.run(graph.compile().ainvoke(initial().model_dump())))
    assert state.error == 'PRODUCT_AGENT_FAILED' and a.inventory_agent.calls == []


def test_cancellation_is_not_a_success_or_failed_agent_result():
    a = adapter(product_agent=FakeAgent(asyncio.CancelledError()))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(a.execute_product_node(initial()))


def test_agent_cannot_mutate_prior_candidate_snapshot():
    class MutatingInventory(FakeAgent):
        async def run(self, **kwargs):
            kwargs['products'][0].price = 1.0
            return await super().run(**kwargs)
    a = adapter(inventory_agent=MutatingInventory(InventoryResult(available_products=['A'])))
    async def run():
        state = await a.execute_product_node(initial())
        before = state.model_dump_json()
        await a.execute_inventory_node(state)
        assert state.model_dump_json() == before
    asyncio.run(run())


def test_no_direct_business_agent_or_service_imports():
    tree = ast.parse(Path('services/query_agent_adapter.py').read_text(encoding='utf-8'))
    allowed = {'__future__','typing','traceback','copy','pydantic','models.schemas',
               'orchestrator.query_graph_state', 'models.planner_schema',
               'models.query_workflow_context'}
    assert all(n.module in allowed for n in ast.walk(tree) if isinstance(n, ast.ImportFrom))
    assert all(alias.name == 'structlog' for n in ast.walk(tree) if isinstance(n, ast.Import) for alias in n.names)


def test_prior_payload_cannot_be_forged_to_bypass_hard_constraints():
    a = adapter()
    state = asyncio.run(a.execute_product_node(initial()))
    state.results['products']['products'][0]['price'] = 9999.0
    with pytest.raises(QueryAdapterError):
        asyncio.run(a.execute_inventory_node(state))
    assert a.inventory_agent.calls == []


def test_duplicate_product_ids_are_not_silently_dropped():
    p = products()[0]
    a = adapter(product_agent=FakeAgent(ProductRecResult(products=[p,p])))
    state = asyncio.run(a.execute_product_node(initial()))
    assert state.error == 'PRODUCT_AGENT_FAILED'


def test_raw_llm_content_is_not_projected_to_adapter_results():
    fake = FakeAgent(ProductRecResult(products=products(), data={
        'raw_response':'PRIVATE_RAW_SENTINEL','candidate_count':2}))
    state = asyncio.run(adapter(product_agent=fake).execute_product_node(initial()))
    assert state.error is None and 'PRIVATE_RAW_SENTINEL' not in state.model_dump_json()


def test_no_implicit_agent_construction():
    state = asyncio.run(QueryAgentAdapter().execute_product_node(initial()))
    assert state.error == 'PRODUCT_AGENT_FAILED'
