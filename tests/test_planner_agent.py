"""Isolated declaration-only planning; no business services or transport."""
import asyncio
import ast
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from agents.base_agent import BaseAgent
from agents.planner_agent import PlannerAgent
from agents.user_query_agent import UserQueryAgent
from models.planner_schema import ExecutionPlan, ExecutionStep, StepName, TaskType
from models.query_intent_schema import NaturalLanguageRequest, ValidatedUserIntent
from models.schemas import AgentResult
from services.query_parser import QueryParser
from services.query_planner import PlannerError, QueryPlanner


def intent(query='旅行拍照手机，预算5000以内'):
    return QueryParser().parse(query)


def test_default_phone_recommendation_plan():
    value = intent()
    plan = QueryPlanner().plan(value)
    assert plan.task_type is TaskType.RECOMMEND
    assert [s.step_name for s in plan.steps] == [StepName.PRODUCT_RETRIEVAL,
        StepName.INVENTORY_CHECK, StepName.MARKETING_GENERATION]
    assert plan.need_inventory and plan.need_marketing and not plan.need_order
    assert plan.intent == value and plan.confidence == value.confidence


def test_multiple_categories_do_not_create_duplicate_steps():
    plan = QueryPlanner().plan(intent('推荐手机和耳机'))
    assert plan.intent.categories == ['手机', '耳机'] and len(plan.steps) == 3


def test_features_alone_are_a_supported_planning_target():
    value = ValidatedUserIntent(raw_query='拍照商品', effective_query='拍照商品',
        positive_features=['拍照'], confidence=0.8, source='RULE')
    assert QueryPlanner().plan(value).task_type is TaskType.RECOMMEND


@pytest.mark.parametrize('inventory,marketing,count', [(True, False, 2),
    (False, True, 2), (False, False, 1), (True, True, 3)])
def test_explicit_planning_policy(inventory, marketing, count):
    plan = QueryPlanner(need_inventory=inventory, need_marketing=marketing).plan(intent())
    assert plan.need_inventory is inventory and plan.need_marketing is marketing
    assert len(plan.steps) == count and not plan.need_order


@pytest.mark.parametrize('flags', [{'need_inventory': 1}, {'need_marketing': 'true'}])
def test_policy_flags_are_actual_booleans(flags):
    with pytest.raises(ValueError):
        QueryPlanner(**flags)


def test_service_clarification_error():
    with pytest.raises(PlannerError) as caught:
        QueryPlanner().plan(intent('手机和耳机各一个，总预算5000'))
    assert caught.value.code == 'PLANNER_NEEDS_CLARIFICATION'


@pytest.mark.parametrize('value', [None, {}, '手机'])
def test_service_rejects_untyped_intent(value):
    with pytest.raises(PlannerError) as caught:
        QueryPlanner().plan(value)
    assert caught.value.code == 'PLAN_INVALID_INTENT'


def test_service_rejects_empty_target():
    value = ValidatedUserIntent(raw_query='预算5000', effective_query='预算5000',
        price_max=5000.0, confidence=1.0, source='RULE')
    with pytest.raises(PlannerError) as caught:
        QueryPlanner().plan(value)
    assert caught.value.code == 'PLAN_INVALID_INTENT'


def test_service_rechecks_mutable_nested_intent():
    value = intent()
    value.categories.append(123)
    with pytest.raises(PlannerError) as caught:
        QueryPlanner().plan(value)
    assert caught.value.code == 'PLAN_INVALID_INTENT'


def test_agent_result_shape_and_lifecycle():
    agent = PlannerAgent()
    result = asyncio.run(agent.run(intent=intent()))
    assert isinstance(agent, BaseAgent) and agent.max_retries == 1
    assert PlannerAgent.run is BaseAgent.run
    assert isinstance(result, AgentResult) and result.agent_name == 'planner'
    assert result.success and result.error_code is None and result.latency_ms >= 0
    assert isinstance(result.data['execution_plan'], ExecutionPlan)
    assert set(result.data) == {'execution_plan'}
    assert json.loads(result.model_dump_json())['data']['execution_plan']['task_type'] == 'RECOMMEND'


def test_user_query_to_planner_chain_stops_at_plan():
    async def chain():
        query_result = await UserQueryAgent().run(request=NaturalLanguageRequest(
            message='旅行拍照手机，预算5000以内'))
        return await PlannerAgent().run(query_result=query_result)
    result = asyncio.run(chain())
    assert result.success and result.data['execution_plan'].intent.price_max == 5000


def test_query_agent_successful_clarification_is_not_a_plan():
    async def chain():
        query_result = await UserQueryAgent().run(request=NaturalLanguageRequest(
            message='手机和耳机各一个，总预算5000'))
        assert query_result.success
        return await PlannerAgent().run(query_result=query_result)
    result = asyncio.run(chain())
    assert not result.success and result.error_code == 'PLAN_NEEDS_CLARIFICATION'
    assert 'execution_plan' not in result.data


@pytest.mark.parametrize('value', [None, {}, '手机'])
def test_agent_invalid_intent(value):
    result = asyncio.run(PlannerAgent().run(intent=value))
    assert not result.success and result.error_code == 'PLAN_INVALID_INTENT'
    assert 'execution_plan' not in result.data


@pytest.mark.parametrize('source', [AgentResult(agent_name='user_query', success=False),
    AgentResult(agent_name='inventory', data={'intent': intent()}),
    AgentResult(agent_name='user_query')])
def test_failed_foreign_or_missing_query_result_is_rejected(source):
    result = asyncio.run(PlannerAgent().run(query_result=source))
    assert result.error_code == 'PLAN_INVALID_INTENT'


def test_agent_does_not_reinterpret_order_words():
    value = ValidatedUserIntent(raw_query='下单手机', effective_query='下单手机',
        categories=['手机'], confidence=1.0, source='RULE')
    plan = QueryPlanner().plan(value)
    assert not plan.need_order and all(s.step_name is not StepName.ORDER_CREATE for s in plan.steps)


@pytest.mark.parametrize('update', [
    {'steps': []}, {'steps': [ExecutionStep(step_name=StepName.INVENTORY_CHECK)]},
    {'need_inventory': False}, {'need_marketing': False}, {'need_order': True},
    {'confidence': '1'}, {'confidence': -0.1}, {'confidence': float('nan')},
    {'need_inventory': 1}, {'extra': 'not allowed'},
    {'task_type': TaskType.ORDER}, {'task_type': TaskType.QUERY},
    {'steps': [ExecutionStep(step_name=StepName.ORDER_CREATE)]},
])
def test_plan_schema_rejects_invalid_structure_and_relationships(update):
    payload = QueryPlanner().plan(intent()).model_dump()
    payload.update(update)
    with pytest.raises(ValidationError):
        ExecutionPlan.model_validate(payload)


def test_step_schema_rejects_illegal_and_non_enum_python_values():
    for value in ('DELETE_DATABASE', 'PRODUCT_RETRIEVAL', 123):
        with pytest.raises(ValidationError):
            ExecutionStep(step_name=value)
    with pytest.raises(ValidationError):
        ExecutionStep(step_name=StepName.PRODUCT_RETRIEVAL, extra='not allowed')


def test_duplicate_or_reordered_steps_are_rejected():
    plan = QueryPlanner().plan(intent())
    for steps in ([plan.steps[0], plan.steps[0], *plan.steps[1:]],
                  [plan.steps[0], plan.steps[2], plan.steps[1]]):
        with pytest.raises(ValidationError):
            ExecutionPlan.model_validate({**plan.model_dump(), 'steps': steps})


def test_schema_json_roundtrip_and_frozen_fields():
    plan = QueryPlanner().plan(intent())
    assert ExecutionPlan.model_validate_json(plan.model_dump_json()) == plan
    with pytest.raises(ValidationError):
        plan.need_order = True
    with pytest.raises(ValidationError):
        plan.steps[0].step_name = StepName.ORDER_CREATE


def test_plan_schema_rejects_clarification_even_if_manually_constructed():
    payload = QueryPlanner().plan(intent()).model_dump()
    payload['intent'] = intent('推荐未知商品')
    with pytest.raises(ValidationError):
        ExecutionPlan.model_validate(payload)


def test_unknown_planner_exception_propagates_once():
    class BrokenPlanner:
        calls = 0
        def plan(self, value):
            self.calls += 1
            raise RuntimeError('synthetic planner bug')
    planner = BrokenPlanner()
    with pytest.raises(RuntimeError, match='synthetic planner bug'):
        asyncio.run(PlannerAgent(planner=planner).run(intent=intent()))
    assert planner.calls == 1


@pytest.mark.parametrize('output', [None, {}, 'empty'])
def test_bad_planner_result_has_generation_error(output):
    class BadPlanner:
        def plan(self, value):
            return output
    result = asyncio.run(PlannerAgent(planner=BadPlanner()).run(intent=intent()))
    assert result.error_code == 'PLAN_GENERATION_FAILED' and not result.success
    assert 'execution_plan' not in result.data


def test_output_plan_must_preserve_intent():
    class ForeignPlanner:
        def plan(self, value):
            return QueryPlanner().plan(intent('推荐耳机'))
    result = asyncio.run(PlannerAgent(planner=ForeignPlanner()).run(intent=intent()))
    assert result.error_code == 'PLAN_GENERATION_FAILED'


def test_mutated_output_plan_is_revalidated():
    class MutatedPlanner:
        def plan(self, value):
            plan = QueryPlanner().plan(value)
            plan.steps.append(ExecutionStep(step_name=StepName.ORDER_CREATE))
            return plan
    result = asyncio.run(PlannerAgent(planner=MutatedPlanner()).run(intent=intent()))
    assert result.error_code == 'PLAN_GENERATION_FAILED'


def test_cancelled_planner_is_not_swallowed():
    class CancelPlanner:
        def plan(self, value):
            raise asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(PlannerAgent(planner=CancelPlanner()).run(intent=intent()))


def test_error_output_and_logs_do_not_echo_raw_query(capsys):
    value = ValidatedUserIntent(raw_query='SENSITIVE_PLANNER_SENTINEL',
        effective_query='SENSITIVE_PLANNER_SENTINEL', confidence=1.0, source='RULE')
    result = asyncio.run(PlannerAgent().run(intent=value))
    assert 'SENSITIVE_PLANNER_SENTINEL' not in result.model_dump_json()
    output = capsys.readouterr()
    assert 'SENSITIVE_PLANNER_SENTINEL' not in output.out + output.err


def test_no_business_imports_or_react_loop():
    allowed = {'__future__', 'enum', 'pydantic', 'traceback', 'models.query_intent_schema',
               'models.planner_schema', 'models.schemas', 'models.query_workflow_context',
               'models.workflow_execution_context',
               'services.query_planner', 'base_agent'}
    for file in ('models/planner_schema.py', 'services/query_planner.py', 'agents/planner_agent.py'):
        tree = ast.parse(Path(file).read_text(encoding='utf-8'))
        assert all(n.module in allowed for n in ast.walk(tree) if isinstance(n, ast.ImportFrom))
        assert not any(isinstance(n, (ast.Import, ast.While)) for n in ast.walk(tree))
