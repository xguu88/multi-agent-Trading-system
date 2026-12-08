"""Injected Fake ports only; --noconftest permits storage-free execution."""
import asyncio
import ast
from pathlib import Path

import pytest
from langgraph.graph import StateGraph, START, END
from pydantic import ValidationError

from models.schemas import (AgentResult, UserProfile, Product, ProductRecResult,
                            InventoryResult, MarketingCopyResult, RecommendationResponse)
from models.query_workflow_context import QueryWorkflowContext
from models.workflow_execution_context import WorkflowExecutionContext
from orchestrator.query_graph_state import QueryGraphState
from orchestrator.query_graph_executor import QueryGraphExecutor
from orchestrator.workflow_context_nodes import (MemoryContextNode, ExperimentContextNode,
    ResponseContextNode, WorkflowContextNodeError)
from services.query_agent_adapter import QueryAgentGraphState, QueryAgentAdapter
from services.query_parser import QueryParser
from services.query_planner import QueryPlanner


def initial(context=None, homepage=False):
    context = context or WorkflowExecutionContext(scene='homepage' if homepage else 'search')
    plan = QueryPlanner().plan(context=context) if homepage else QueryPlanner().plan(
        QueryParser().parse('拍照手机，预算5000以内'))
    model = QueryAgentGraphState if homepage else QueryGraphState
    return model(intent=plan.intent, plan=plan, context=context)


class FakeMemory:
    def __init__(self, profile):
        self.profile, self.calls = profile, []

    async def get_user_profile(self, state):
        self.calls.append(state)
        return self.profile


class FakeExperiment:
    def __init__(self, strategy):
        self.strategy, self.calls = strategy, []

    async def resolve_strategy(self, state):
        self.calls.append(state)
        return self.strategy


def test_state_without_context_is_backward_compatible():
    state = initial()
    payload = state.model_dump()
    del payload['context']
    restored = QueryGraphState.model_validate(payload)
    assert isinstance(restored.context, WorkflowExecutionContext)
    assert restored.user_profile is None and restored.strategy is None
    assert restored.top_k is None and not restored.context.exposure_pending


def test_no_memory_returns_none_without_fabricated_profile():
    state = initial(QueryWorkflowContext(user_profile=UserProfile(user_id='synthetic')))
    output = asyncio.run(MemoryContextNode().execute(state))
    assert output.user_profile is None
    assert output.plan == state.plan and output.intent == state.intent
    assert output.results == {} and output.completed_steps == []
    assert state.user_profile is not None


def test_profile_injection_preserves_other_context_fields():
    profile = UserProfile(user_id='synthetic', preferred_categories=['手机'])
    state = initial(WorkflowExecutionContext(strategy='value', top_k=3, request_source='offline'))
    memory = FakeMemory(profile)
    output = asyncio.run(MemoryContextNode(memory).execute(state))
    assert output.user_profile == profile and len(memory.calls) == 1
    assert output.strategy == 'value' and output.top_k == 3
    assert output.context.request_source == 'offline'
    assert not output.context.exposure_pending


@pytest.mark.parametrize('strategy', ['value','relevance',None])
def test_strategy_resolver_transmits_only_allowed_strategy(strategy):
    resolver = FakeExperiment(strategy)
    output = asyncio.run(ExperimentContextNode(resolver).execute(initial()))
    assert output.strategy == strategy and len(resolver.calls) == 1


def test_no_experiment_preserves_injected_strategy():
    output = asyncio.run(ExperimentContextNode().execute(initial(QueryWorkflowContext(strategy='value'))))
    assert output.strategy == 'value'


@pytest.mark.parametrize('homepage', [False, True])
def test_homepage_and_search_use_same_context_rules(homepage):
    async def run():
        state = initial(homepage=homepage)
        profile = UserProfile(user_id='synthetic')
        state = await MemoryContextNode(FakeMemory(profile)).execute(state)
        return await ExperimentContextNode(FakeExperiment('value')).execute(state)
    output = asyncio.run(run())
    assert output.user_profile.user_id == 'synthetic' and output.strategy == 'value'
    assert output.intent.effective_query == ('homepage' if homepage else '拍照手机，预算5000以内')
    assert output.results == {}


def test_resolver_receives_copy_cannot_mutate_request_context_or_plan():
    class MutatingMemory:
        async def get_user_profile(self, state):
            state.context = state.context.model_copy(update={'top_k':19})
            state.plan.steps.clear()
            return UserProfile(user_id='synthetic')
    state = initial(QueryWorkflowContext(top_k=3))
    output = asyncio.run(MemoryContextNode(MutatingMemory()).execute(state))
    assert output.top_k == state.top_k == 3
    assert len(output.plan.steps) == len(state.plan.steps) == 3


@pytest.mark.parametrize('node', ['memory','experiment'])
def test_unknown_program_error_propagates_not_empty_context(node):
    error = RuntimeError('Synthetic internal error')
    class Broken:
        async def get_user_profile(self, state):
            raise error
        async def resolve_strategy(self, state):
            raise error
    instance = MemoryContextNode(Broken()) if node == 'memory' else ExperimentContextNode(Broken())
    with pytest.raises(RuntimeError) as caught:
        asyncio.run(instance.execute(initial()))
    assert caught.value is error


@pytest.mark.parametrize('node', ['memory','experiment'])
def test_cancellation_is_not_reclassified(node):
    class Cancelled:
        async def get_user_profile(self, state):
            raise asyncio.CancelledError()
        async def resolve_strategy(self, state):
            raise asyncio.CancelledError()
    instance = MemoryContextNode(Cancelled()) if node == 'memory' else ExperimentContextNode(Cancelled())
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(instance.execute(initial()))


@pytest.mark.parametrize('bad', [{}, 'profile', 1])
def test_memory_wrong_result_has_stable_error(bad):
    with pytest.raises(WorkflowContextNodeError) as caught:
        asyncio.run(MemoryContextNode(FakeMemory(bad)).execute(initial()))
    assert caught.value.code == 'WORKFLOW_MEMORY_PROFILE_INVALID'


def test_mutated_profile_is_revalidated():
    bad = UserProfile(user_id='synthetic').model_copy(update={'price_range':(10.0, 1.0)})
    with pytest.raises(WorkflowContextNodeError) as caught:
        asyncio.run(MemoryContextNode(FakeMemory(bad)).execute(initial()))
    assert caught.value.code == 'WORKFLOW_MEMORY_PROFILE_INVALID'
    assert isinstance(caught.value.__cause__, ValidationError)


def test_invalid_strategy_is_not_used_or_logged(capsys):
    with pytest.raises(WorkflowContextNodeError) as caught:
        asyncio.run(ExperimentContextNode(FakeExperiment('PRIVATE_CONTEXT_SENTINEL')).execute(initial()))
    assert caught.value.code == 'WORKFLOW_EXPERIMENT_STRATEGY_INVALID'
    assert 'PRIVATE_CONTEXT_SENTINEL' not in str(caught.value)
    logs = capsys.readouterr()
    assert 'PRIVATE_CONTEXT_SENTINEL' not in logs.out + logs.err


def test_response_requires_completed_graph():
    with pytest.raises(WorkflowContextNodeError) as caught:
        asyncio.run(ResponseContextNode().execute(initial()))
    assert caught.value.code == 'WORKFLOW_RESPONSE_INCOMPLETE'


def test_response_placeholder_is_idempotent_and_does_not_change_results():
    async def run():
        final = await QueryGraphExecutor().execute(initial().plan)
        marked = await ResponseContextNode().execute(final)
        again = await ResponseContextNode().execute(marked)
        return final, marked, again
    final, marked, again = asyncio.run(run())
    assert marked.context.exposure_pending and marked == again
    assert marked.results == final.results and marked.plan == final.plan
    assert final.context.exposure_pending is False


def test_failed_agent_never_marks_exposure_pending():
    async def run():
        state = await QueryGraphExecutor(mode='agent').execute(initial().plan)
        return await ResponseContextNode().execute(state)
    output = asyncio.run(run())
    assert output.error == 'PRODUCT_AGENT_FAILED' and not output.context.exposure_pending


def test_context_nodes_reject_changes_after_business_execution():
    state = asyncio.run(QueryGraphExecutor().execute(initial().plan))
    for node in (MemoryContextNode(), ExperimentContextNode()):
        with pytest.raises(WorkflowContextNodeError) as caught:
            asyncio.run(node.execute(state))
        assert caught.value.code == 'WORKFLOW_CONTEXT_NODE_OUT_OF_ORDER'


def test_context_does_not_pollute_public_dto():
    context = WorkflowExecutionContext(user_profile=UserProfile(user_id='synthetic',
        real_time_tags={'private':'PRIVATE_CONTEXT_SENTINEL'}), exposure_pending=True)
    response = RecommendationResponse(request_id='synthetic', user_id='synthetic',
        agent_results={'context':AgentResult(agent_name='context',
            data={'workflow_context':context.model_dump()})})
    public = response.model_dump_json()
    assert 'PRIVATE_CONTEXT_SENTINEL' not in public
    assert 'workflow_context' not in public and 'exposure_pending' not in public
    assert 'context' not in RecommendationResponse.model_fields


def test_base_and_agent_state_share_execution_context_contract():
    state = initial()
    converted = QueryAgentGraphState.model_validate(state.model_dump())
    assert converted.context == state.context
    assert type(converted).model_fields['context'].annotation is WorkflowExecutionContext


def test_extended_context_survives_executor_roundtrip():
    async def run():
        context = WorkflowExecutionContext(strategy='value', top_k=3, exposure_pending=False)
        mock = await QueryGraphExecutor().execute(initial().plan, context=context)
        runtime = await QueryGraphExecutor(mode='agent').execute(initial().plan, context=context)
        return context, mock, runtime
    context, mock, runtime = asyncio.run(run())
    assert mock.context == runtime.context == context


def test_defaults_are_not_shared_between_requests():
    a, b = initial(), initial()
    assert a.context is not b.context
    a.context = a.context.model_copy(update={'exposure_pending':True})
    assert not b.context.exposure_pending


@pytest.mark.parametrize('value', [1, 'true', None])
def test_pending_flag_is_strict_boolean(value):
    with pytest.raises(ValidationError):
        WorkflowExecutionContext(exposure_pending=value)


@pytest.mark.parametrize('homepage', [False,True])
def test_actual_isolated_langgraph_nodes_forward_context_to_fake_agents(homepage):
    profile = UserProfile(user_id='synthetic')
    calls = []
    class Fake:
        def __init__(self, name, result):
            self.name, self.result = name, result
        async def run(self, **kwargs):
            calls.append((self.name, kwargs))
            return self.result
    product = Product(product_id='A', name='Synthetic', category='手机', price=3000, stock=2)
    adapter = QueryAgentAdapter(
        Fake('product', ProductRecResult(products=[product])),
        Fake('inventory', InventoryResult(available_products=['A'])),
        Fake('marketing', MarketingCopyResult(copies=[{'product_id':'A','copy':'Synthetic'}])))
    graph = StateGraph(QueryAgentGraphState)
    nodes = [('memory',MemoryContextNode(FakeMemory(profile))),
             ('experiment',ExperimentContextNode(FakeExperiment('value'))),
             ('product',adapter.product_retrieval_adapter),
             ('inventory',adapter.inventory_check_adapter),
             ('marketing',adapter.marketing_generation_adapter),
             ('response',ResponseContextNode())]
    previous = START
    for name, node in nodes:
        graph.add_node(name,node)
        graph.add_edge(previous,name)
        previous = name
    graph.add_edge(previous,END)
    state = initial(WorkflowExecutionContext(scene='homepage' if homepage else 'search', top_k=3), homepage)
    output = asyncio.run(graph.compile().ainvoke(state.model_dump()))
    final = QueryAgentGraphState.model_validate(output)
    assert [name for name, _ in calls] == ['product','inventory','marketing']
    assert calls[0][1]['user_profile'] == calls[2][1]['user_profile'] == profile
    assert calls[0][1]['strategy'] == 'value' and calls[0][1]['num_items'] == 3
    assert final.context.exposure_pending and final.error is None


def test_nodes_have_no_storage_redis_llm_or_production_imports():
    allowed = {'__future__','typing','pydantic','models.schemas',
        'models.workflow_execution_context','query_graph_state'}
    tree = ast.parse(Path('orchestrator/workflow_context_nodes.py').read_text(encoding='utf-8'))
    assert all(n.module in allowed for n in ast.walk(tree) if isinstance(n,ast.ImportFrom))
    assert not any(isinstance(n,ast.Import) for n in ast.walk(tree))


def test_nodes_can_run_with_storage_and_network_access_forbidden(monkeypatch):
    import sqlite3
    import socket
    import redis
    import redis.asyncio
    async def denied_async(*args,**kwargs):
        pytest.fail('Real Redis prohibited')
    def denied(*args,**kwargs):
        pytest.fail('Real storage or network prohibited')
    async def run():
        # Build loop BEFORE denying socketpair; restore BEFORE loop/fixture cleanup.
        with monkeypatch.context() as guard:
            guard.setattr(socket.socket,'connect',denied)
            guard.setattr(sqlite3,'connect',denied)
            guard.setattr(redis.Redis,'execute_command',denied)
            guard.setattr(redis.asyncio.Redis,'execute_command',denied_async)
            state = await MemoryContextNode(FakeMemory(UserProfile(user_id='synthetic'))).execute(initial())
            return await ExperimentContextNode(FakeExperiment('value')).execute(state)
    assert asyncio.run(run()).strategy == 'value'
