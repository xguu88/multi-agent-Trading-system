"""Storage/network-free compatibility tests. All business ports are Fakes."""
import asyncio

import pytest
from pydantic import ValidationError

from models.schemas import UserProfile, Product, ProductRecResult, InventoryResult, MarketingCopyResult, AgentResult
from models.planner_schema import ExecutionPlan
from models.query_workflow_context import QueryWorkflowContext, HomepageExecutionPlan
from orchestrator.query_graph_executor import QueryGraphExecutor, QueryGraphError
from services.query_parser import QueryParser
from services.query_planner import QueryPlanner, PlannerError


def search_plan():
    return QueryPlanner().plan(QueryParser().parse('拍照手机，预算5000以内'))


class FakeAgent:
    def __init__(self, name, result, order):
        self.name, self.result, self.order = name, result, order
        self.calls = []

    async def run(self, **kwargs):
        self.calls.append(kwargs)
        self.order.append(self.name)
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


def runtime(fail=None):
    order = []
    product = Product(product_id='A', name='Synthetic', category='手机', price=4000, stock=2)
    agents = [FakeAgent('product', ProductRecResult(products=[product]), order),
              FakeAgent('inventory', InventoryResult(available_products=['A']), order),
              FakeAgent('marketing', MarketingCopyResult(copies=[{'product_id':'A','copy':'Synthetic'}]), order)]
    if fail is not None:
        names = ['product_rec','inventory','marketing_copy']
        agents[fail].result = AgentResult(agent_name=names[fail], success=False, error_code='SYNTHETIC_FAILURE')
    return QueryGraphExecutor(product_agent=agents[0], inventory_agent=agents[1],
                              marketing_agent=agents[2]), agents, order


def test_mock_mode_unchanged():
    result = asyncio.run(QueryGraphExecutor().execute(search_plan()))
    assert result.results == {'products':'PENDING_PRODUCT_RETRIEVAL',
        'inventory':'PENDING_INVENTORY_CHECK','marketing':'PENDING_MARKETING'}


def test_agent_injection_executes_in_order_and_forwards_context():
    executor, agents, order = runtime()
    profile = UserProfile(user_id='synthetic', preferred_categories=['手机'])
    context = QueryWorkflowContext(user_profile=profile, strategy='value', top_k=3,
                                  scene='search', request_source='isolated-test')
    output = asyncio.run(executor.execute(search_plan(), context=context))
    assert order == ['product','inventory','marketing']
    assert output.error is None and output.current_step is None
    assert agents[0].calls[0]['user_profile'] == profile
    assert agents[0].calls[0]['strategy'] == 'value'
    assert agents[0].calls[0]['num_items'] == 3
    assert agents[2].calls[0]['user_profile'] == profile
    assert [p.product_id for p in agents[1].calls[0]['products']] == ['A']
    assert output.context.model_dump(exclude={'exposure_pending'}) == context.model_dump()
    assert output.context.exposure_pending is False


def test_absent_profile_and_strategy_remain_none():
    executor, agents, _ = runtime()
    asyncio.run(executor.execute(search_plan()))
    assert agents[0].calls[0]['strategy'] is None
    assert agents[0].calls[0]['user_profile'] is None
    assert agents[0].calls[0]['num_items'] == 10


def test_homepage_cold_start_is_explicit_and_has_no_fabricated_preferences():
    context = QueryWorkflowContext(scene='homepage', top_k=2)
    plan = QueryPlanner().plan(context=context)
    assert isinstance(plan, HomepageExecutionPlan)
    assert not plan.intent.categories and not plan.intent.positive_features
    assert not plan.intent.needs_clarification and plan.confidence == 0
    executor, agents, order = runtime()
    output = asyncio.run(executor.execute(plan, context=context))
    assert output.error is None and order == ['product','inventory','marketing']
    assert agents[0].calls[0]['query'] == 'homepage'
    assert output.plan.homepage is True


def test_search_intent_wins_over_homepage_context():
    intent = QueryParser().parse('推荐手机')
    plan = QueryPlanner().plan(intent, context=QueryWorkflowContext(scene='homepage'))
    assert type(plan) is ExecutionPlan and plan.intent == intent


def test_search_unknown_still_requires_clarification():
    with pytest.raises(PlannerError) as caught:
        QueryPlanner().plan(QueryParser().parse('homepage'))
    assert caught.value.code == 'PLANNER_NEEDS_CLARIFICATION'


@pytest.mark.parametrize('stage,code', [(0,'PRODUCT_AGENT_FAILED'),
    (1,'INVENTORY_AGENT_FAILED'), (2,'MARKETING_AGENT_FAILED')])
def test_failed_agent_stops_downstream_and_retains_error(stage, code):
    executor, agents, order = runtime(stage)
    output = asyncio.run(executor.execute(search_plan()))
    assert output.error == code
    assert len(order) == stage + 1
    assert all(not a.calls for a in agents[stage+1:])
    assert len(output.completed_steps) == stage


def test_agent_exception_is_explicit_failure_not_empty_success():
    executor, agents, _ = runtime()
    agents[0].result = RuntimeError('PRIVATE_TEST_SENTINEL')
    output = asyncio.run(executor.execute(search_plan()))
    assert output.error == 'PRODUCT_AGENT_FAILED'
    assert 'PRIVATE_TEST_SENTINEL' not in output.model_dump_json()


def test_cancellation_propagates():
    executor, agents, _ = runtime()
    agents[0].result = asyncio.CancelledError()
    from langgraph.errors import NodeCancelledError
    with pytest.raises((asyncio.CancelledError, NodeCancelledError)):
        asyncio.run(executor.execute(search_plan()))


@pytest.mark.parametrize('options', [{'top_k':0}, {'top_k':21}, {'top_k':True},
                                   {'strategy':'invented'}, {'unknown':1}])
def test_context_strict_boundary(options):
    with pytest.raises(ValidationError):
        QueryWorkflowContext(**options)


def test_missing_agent_does_not_construct_one():
    result = asyncio.run(QueryGraphExecutor(mode='agent').execute(search_plan()))
    assert result.error == 'PRODUCT_AGENT_FAILED'


def test_homepage_marker_cannot_bypass_search_schema():
    plan = QueryPlanner().plan(context=QueryWorkflowContext(scene='homepage'))
    with pytest.raises(ValidationError):
        ExecutionPlan.model_validate(plan.model_dump())
    mutated = plan.model_copy(update={'intent':QueryParser().parse('推荐手机')})
    with pytest.raises(QueryGraphError) as caught:
        asyncio.run(QueryGraphExecutor(mode='agent').execute(mutated))
    assert caught.value.code == 'PLAN_UNSUPPORTED'


def test_homepage_context_mismatch_rejected_before_agent_calls():
    executor, agents, _ = runtime()
    plan = QueryPlanner().plan(context=QueryWorkflowContext(scene='homepage'))
    with pytest.raises(QueryGraphError) as caught:
        asyncio.run(executor.execute(plan, context=QueryWorkflowContext(scene='search')))
    assert caught.value.code == 'GRAPH_HOMEPAGE_CONTEXT_MISMATCH'
    assert not any(a.calls for a in agents)


def test_no_storage_network_or_llm_dependencies_created(monkeypatch):
    import socket
    # Restore before autouse fixtures close their temporary SQLite engines;
    # Windows asyncio itself needs a local socketpair during that teardown.
    with monkeypatch.context() as guarded:
        guarded.setattr(socket.socket, 'connect', lambda *args: pytest.fail('Network forbidden'))
        runtime()
        QueryPlanner().plan(context=QueryWorkflowContext(scene='homepage'))
