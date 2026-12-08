"""Mock-only LangGraph execution. Run --noconftest for storage-free isolation."""
import asyncio
import ast
import json
from pathlib import Path

import pytest
from pydantic import ValidationError
from langgraph.errors import NodeCancelledError

from models.planner_schema import ExecutionPlan, ExecutionStep, StepName, TaskType
from orchestrator.query_graph_state import QueryGraphState
from orchestrator.query_graph_executor import QueryGraphError, QueryGraphExecutor
from services.query_parser import QueryParser
from services.query_planner import QueryPlanner


def plan(**policy):
    return QueryPlanner(**policy).plan(QueryParser().parse('旅行拍照手机，预算5000以内'))


def test_full_recommendation_order_and_result():
    calls = []
    class RecordingExecutor(QueryGraphExecutor):
        async def product_retrieval_node(self, state):
            calls.append('PRODUCT_RETRIEVAL')
            return await super().product_retrieval_node(state)
        async def inventory_check_node(self, state):
            calls.append('INVENTORY_CHECK')
            return await super().inventory_check_node(state)
        async def marketing_generation_node(self, state):
            calls.append('MARKETING_GENERATION')
            return await super().marketing_generation_node(state)
    original = plan()
    result = asyncio.run(RecordingExecutor().execute(original))
    assert isinstance(result, QueryGraphState)
    assert calls == result.completed_steps == ['PRODUCT_RETRIEVAL', 'INVENTORY_CHECK', 'MARKETING_GENERATION']
    assert result.results == {'products': 'PENDING_PRODUCT_RETRIEVAL',
        'inventory': 'PENDING_INVENTORY_CHECK', 'marketing': 'PENDING_MARKETING'}
    assert result.plan == original and result.intent == original.intent
    assert result.current_step is None and result.error is None


def test_states_seen_by_nodes_are_explicit_snapshots():
    snapshots = []
    class Observer(QueryGraphExecutor):
        async def inventory_check_node(self, state):
            snapshots.append(state.model_dump())
            return await super().inventory_check_node(state)
        async def marketing_generation_node(self, state):
            snapshots.append(state.model_dump())
            return await super().marketing_generation_node(state)
    asyncio.run(Observer().execute(plan()))
    assert snapshots[0]['completed_steps'] == ['PRODUCT_RETRIEVAL']
    assert snapshots[0]['results'] == {'products': 'PENDING_PRODUCT_RETRIEVAL'}
    assert snapshots[1]['completed_steps'] == ['PRODUCT_RETRIEVAL', 'INVENTORY_CHECK']


@pytest.mark.parametrize('inventory,marketing,steps', [
    (False, False, ['PRODUCT_RETRIEVAL']),
    (True, False, ['PRODUCT_RETRIEVAL', 'INVENTORY_CHECK']),
    (False, True, ['PRODUCT_RETRIEVAL', 'MARKETING_GENERATION']),
])
def test_only_planned_nodes_execute(inventory, marketing, steps):
    result = asyncio.run(QueryGraphExecutor().execute(plan(need_inventory=inventory, need_marketing=marketing)))
    assert result.completed_steps == steps
    assert ('inventory' in result.results) is inventory
    assert ('marketing' in result.results) is marketing


@pytest.mark.parametrize('empty', [None, plan().model_copy(update={'steps': []})])
def test_empty_plan_rejected(empty):
    with pytest.raises(QueryGraphError) as caught:
        asyncio.run(QueryGraphExecutor().execute(empty))
    assert caught.value.code == 'PLAN_EMPTY'


@pytest.mark.parametrize('task,code', [(TaskType.QUERY, 'GRAPH_QUERY_ONLY'),
                                      (TaskType.ORDER, 'GRAPH_UNSUPPORTED_TASK')])
def test_reserved_tasks_never_execute_nodes(task, code):
    class NeverExecutor(QueryGraphExecutor):
        async def product_retrieval_node(self, state):
            raise AssertionError('Reserved task must not execute')
    reserved = plan().model_copy(update={'task_type': task})
    with pytest.raises(QueryGraphError) as caught:
        asyncio.run(NeverExecutor().execute(reserved))
    assert caught.value.code == code


@pytest.mark.parametrize('invalid', [
    {}, 'recommend', plan().model_copy(update={'task_type': 'UNKNOWN'}),
    plan().model_copy(update={'need_order': True}),
    plan().model_copy(update={'steps': [ExecutionStep.model_construct(step_name='DELETE_DATABASE')]}),
    plan().model_copy(update={'steps': [ExecutionStep(step_name=StepName.ORDER_CREATE)]}),
])
def test_unsupported_plan_or_step_rejected(invalid):
    with pytest.raises(QueryGraphError) as caught:
        asyncio.run(QueryGraphExecutor().execute(invalid))
    assert caught.value.code == 'PLAN_UNSUPPORTED'


def test_node_exception_preserves_cause_and_stops_following_nodes(capsys):
    calls = []
    original_error = RuntimeError('SENSITIVE_NODE_SENTINEL')
    class BrokenExecutor(QueryGraphExecutor):
        async def inventory_check_node(self, state):
            calls.append('inventory')
            raise original_error
        async def marketing_generation_node(self, state):
            calls.append('marketing')
            return await super().marketing_generation_node(state)
    with pytest.raises(QueryGraphError) as caught:
        asyncio.run(BrokenExecutor().execute(plan()))
    assert caught.value.code == 'GRAPH_EXECUTION_FAILED'
    assert caught.value.__cause__ is original_error
    assert str(caught.value) == 'GRAPH_EXECUTION_FAILED'
    assert calls == ['inventory']
    output = capsys.readouterr()
    assert 'SENSITIVE_NODE_SENTINEL' not in output.out + output.err


def test_node_cancellation_is_not_swallowed():
    class CancelExecutor(QueryGraphExecutor):
        async def inventory_check_node(self, state):
            raise asyncio.CancelledError()
    with pytest.raises(NodeCancelledError) as caught:
        asyncio.run(CancelExecutor().execute(plan()))
    assert isinstance(caught.value.__cause__, asyncio.CancelledError)


def test_external_task_cancellation_is_preserved():
    async def run():
        entered = asyncio.Event()
        wait = asyncio.Event()
        class WaitingExecutor(QueryGraphExecutor):
            async def inventory_check_node(self, state):
                entered.set()
                await wait.wait()
                return await super().inventory_check_node(state)
        task = asyncio.create_task(WaitingExecutor().execute(plan()))
        await asyncio.wait_for(entered.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(run())


@pytest.mark.parametrize('bad_update', [
    {'hidden_state': 'secret'}, {'results': {'products': 'REAL_PRODUCT'}},
    {'completed_steps': ['PRODUCT_RETRIEVAL', 'MARKETING_GENERATION']},
    {'error': 'GRAPH_EXECUTION_FAILED'},
])
def test_bad_node_update_is_not_silently_ignored(bad_update):
    class BadExecutor(QueryGraphExecutor):
        async def product_retrieval_node(self, state):
            update = await super().product_retrieval_node(state)
            update.update(bad_update)
            return update
    with pytest.raises(QueryGraphError) as caught:
        asyncio.run(BadExecutor().execute(plan()))
    assert caught.value.code == 'GRAPH_EXECUTION_FAILED'


def test_node_cannot_rewrite_plan_or_intent():
    class RewriteExecutor(QueryGraphExecutor):
        async def product_retrieval_node(self, state):
            other = QueryPlanner().plan(QueryParser().parse('推荐耳机'))
            update = await super().product_retrieval_node(state)
            update.update(intent=other.intent, plan=other)
            return update
    with pytest.raises(QueryGraphError) as caught:
        asyncio.run(RewriteExecutor().execute(plan()))
    assert caught.value.code == 'GRAPH_EXECUTION_FAILED'


def test_node_cannot_jump_over_required_step():
    class JumpExecutor(QueryGraphExecutor):
        async def product_retrieval_node(self, state):
            return {'completed_steps': ['PRODUCT_RETRIEVAL', 'INVENTORY_CHECK', 'MARKETING_GENERATION'],
                'current_step': 'MARKETING_GENERATION', 'results': {
                    'products': 'PENDING_PRODUCT_RETRIEVAL', 'inventory': 'PENDING_INVENTORY_CHECK',
                    'marketing': 'PENDING_MARKETING'}}
    with pytest.raises(QueryGraphError) as caught:
        asyncio.run(JumpExecutor().execute(plan()))
    assert caught.value.code == 'GRAPH_EXECUTION_FAILED'


@pytest.mark.parametrize('change', [
    {'extra': 'secret'}, {'current_step': 123}, {'completed_steps': 'PRODUCT_RETRIEVAL'},
    {'completed_steps': [123]}, {'results': []}, {'error': 123},
    {'completed_steps': ['UNKNOWN']}, {'results': {'hidden_result': 'data'}},
])
def test_state_is_strict_and_explicit(change):
    original = plan()
    with pytest.raises(ValidationError):
        QueryGraphState.model_validate({'intent': original.intent, 'plan': original, **change})


def test_state_rejects_intent_plan_mismatch():
    with pytest.raises(ValidationError):
        QueryGraphState(intent=QueryParser().parse('推荐耳机'), plan=plan())


def test_result_json_and_repeatable_isolated_state():
    executor = QueryGraphExecutor()
    async def run_twice():
        return await asyncio.gather(executor.execute(plan()), executor.execute(plan(need_marketing=False)))
    first, second = asyncio.run(run_twice())
    assert len(first.completed_steps) == 3 and len(second.completed_steps) == 2
    assert QueryGraphState.model_validate_json(first.model_dump_json()) == first
    assert json.loads(first.model_dump_json())['results']['marketing'] == 'PENDING_MARKETING'


def test_inputs_not_mutated():
    original = plan()
    before = original.model_dump_json()
    asyncio.run(QueryGraphExecutor().execute(original))
    assert original.model_dump_json() == before


def test_isolated_modules_do_not_import_production_agents_services_or_graph():
    allowed = {'__future__', 'typing', 'traceback', 'pydantic', 'langgraph.graph', 'langgraph.errors',
        'models.query_intent_schema', 'models.planner_schema', 'query_graph_state',
        'models.query_workflow_context', 'models.workflow_execution_context',
        'services.query_agent_adapter', 'business_agent_nodes', 'models.workflow_response'}
    for file in ('orchestrator/query_graph_state.py', 'orchestrator/query_graph_executor.py'):
        tree = ast.parse(Path(file).read_text(encoding='utf-8'))
        assert all(n.module in allowed for n in ast.walk(tree) if isinstance(n, ast.ImportFrom))
        assert not any(isinstance(n, (ast.Import, ast.While)) for n in ast.walk(tree))
