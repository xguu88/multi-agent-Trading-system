"""Plan admission checks and Fake Workflow boundaries, offline only."""
import asyncio
from copy import deepcopy

import pytest
from pydantic import ValidationError

from models.planner_schema import ExecutionStep, StepName, TaskType
from models.query_intent_schema import ValidatedUserIntent
from models.workflow_execution_context import WorkflowExecutionContext
from models.execution_plan_guard import ExecutionPlanViolation, ExecutionPlanGuardResult
from services.query_planner import QueryPlanner
from services.execution_plan_guard import ExecutionPlanGuard


def intent(**changes):
    return ValidatedUserIntent(raw_query='PRIVATE_QUERY_SENTINEL手机', effective_query='PRIVATE_QUERY_SENTINEL手机',
        categories=['手机'], confidence=1., source='RULE').model_copy(update=changes)


def plan():
    return QueryPlanner().plan(intent())


def steps(*names):
    return [ExecutionStep(step_name=name) if isinstance(name,StepName) else
            ExecutionStep.model_construct(step_name=name) for name in names]


def codes(result):
    assert not result.success and result.validated_plan is None
    assert result.error_code == result.violations[0].violation_code
    return {violation.violation_code for violation in result.violations}


def test_valid_recommend_plan_and_safe_serialization():
    original = plan()
    result = ExecutionPlanGuard().validate(original,intent())
    assert result.success and result.validated_plan.plan == original
    assert result.validated_plan.plan is not original
    assert result.validated_plan.steps == ('PRODUCT_RETRIEVAL','INVENTORY_CHECK','MARKETING_GENERATION')
    assert 'PRIVATE_QUERY_SENTINEL' not in result.model_dump_json()
    assert 'PRIVATE_QUERY_SENTINEL' not in repr(result)


def test_valid_homepage_plan_preserves_subclass():
    original = QueryPlanner().plan(context=WorkflowExecutionContext(scene='homepage'))
    result = ExecutionPlanGuard().validate(original,original.intent)
    assert result.success and type(result.validated_plan.plan) is type(original)
    assert result.validated_plan.plan.homepage is True


def test_unknown_step_no_raw_step_in_diagnostics():
    bad = plan().model_copy(update={'steps':steps('PRIVATE_STEP_SENTINEL')})
    result = ExecutionPlanGuard().validate(bad,intent())
    assert 'UNKNOWN_PLAN_STEP' in codes(result)
    assert result.violations[0].step == 'UNKNOWN'
    assert 'PRIVATE_' not in result.model_dump_json()


def test_invalid_step_order():
    bad = plan().model_copy(update={'steps':steps(StepName.MARKETING_GENERATION,StepName.PRODUCT_RETRIEVAL)})
    assert 'INVALID_STEP_ORDER' in codes(ExecutionPlanGuard().validate(bad,intent()))


def test_marketing_missing_product():
    bad = plan().model_copy(update={'steps':steps(StepName.MARKETING_GENERATION)})
    assert 'MISSING_PRODUCT_DEPENDENCY' in codes(ExecutionPlanGuard().validate(bad,intent()))


@pytest.mark.parametrize('order', ['ORDER', StepName.ORDER_CREATE])
def test_order_missing_inventory_and_no_authorization(order):
    bad = plan().model_copy(update={'steps':steps(StepName.PRODUCT_RETRIEVAL,order), 'need_order':True})
    result = ExecutionPlanGuard().validate(bad,intent())
    assert 'MISSING_ORDER_DEPENDENCY' in codes(result)
    assert 'INTENT_PLAN_MISMATCH' in codes(result)


def test_order_with_all_dependencies_still_not_authorized():
    bad = plan().model_copy(update={'steps':steps(StepName.PRODUCT_RETRIEVAL,StepName.INVENTORY_CHECK,
        StepName.ORDER_CREATE),'need_order':True,'task_type':TaskType.ORDER})
    assert 'INTENT_PLAN_MISMATCH' in codes(ExecutionPlanGuard().validate(bad,intent()))


def test_duplicates():
    bad = plan().model_copy(update={'steps':steps(StepName.PRODUCT_RETRIEVAL,StepName.PRODUCT_RETRIEVAL)})
    assert 'DUPLICATE_PLAN_STEP' in codes(ExecutionPlanGuard().validate(bad,intent()))


def test_empty_plan():
    bad = plan().model_copy(update={'steps':[]})
    assert ExecutionPlanGuard().validate(bad,intent()).error_code == 'EMPTY_EXECUTION_PLAN'


def test_complex_plan():
    bad = plan().model_copy(update={'steps':steps(*([StepName.PRODUCT_RETRIEVAL]*11))})
    assert ExecutionPlanGuard().validate(bad,intent()).error_code == 'PLAN_TOO_COMPLEX'


def test_intent_mismatch():
    assert 'INTENT_PLAN_MISMATCH' in codes(ExecutionPlanGuard().validate(plan(),intent(categories=['耳机'])))


def test_plan_and_intent_not_changed_on_failure():
    bad = plan().model_copy(update={'steps':steps(StepName.MARKETING_GENERATION)})
    expected = intent()
    before_plan, before_intent = deepcopy(bad.__dict__), deepcopy(expected.__dict__)
    ExecutionPlanGuard().validate(bad,expected)
    assert bad.__dict__ == before_plan and expected.__dict__ == before_intent


def test_unknown_exception_propagates(monkeypatch):
    import services.execution_plan_guard as module
    def broken(*args): raise RuntimeError('PRIVATE_PROGRAM_ERROR')
    monkeypatch.setattr(module,'validate_intent',broken)
    with pytest.raises(RuntimeError,match='PRIVATE_PROGRAM_ERROR'):
        ExecutionPlanGuard().validate(plan(),intent())


@pytest.mark.parametrize('bad', [None, {}, 'raw plan', 1])
def test_wrong_top_level_schema(bad):
    assert ExecutionPlanGuard().validate(bad,intent()).error_code == 'PLAN_SCHEMA_ERROR'


def test_flags_schema_revalidated():
    bad = plan().model_copy(update={'need_marketing':'true'})
    assert 'PLAN_SCHEMA_ERROR' in codes(ExecutionPlanGuard().validate(bad,intent()))


def test_clarification_intent_rejected():
    expected = intent(needs_clarification=True,clarification_question='需要澄清')
    assert 'INTENT_PLAN_MISMATCH' in codes(ExecutionPlanGuard().validate(plan(),expected))


def test_strict_models_cannot_store_arbitrary_messages():
    with pytest.raises(ValidationError):
        ExecutionPlanViolation(violation_code='UNKNOWN_PLAN_STEP',step='UNKNOWN',message='PRIVATE_EXCEPTION')
    with pytest.raises(ValidationError): ExecutionPlanGuardResult(success='true')
    with pytest.raises(ValidationError): ExecutionPlanGuardResult(success=True)
    with pytest.raises(ValidationError): ExecutionPlanGuardResult(success=False,error_code='UNKNOWN_PLAN_STEP')
    with pytest.raises(ValidationError):
        ExecutionPlanViolation(violation_code='UNKNOWN_PLAN_STEP',step='UNKNOWN',message='Unknown plan step.',query='PRIVATE')
    violation = ExecutionPlanViolation(violation_code='UNKNOWN_PLAN_STEP',step='UNKNOWN',message='Unknown plan step.')
    with pytest.raises(ValidationError): violation.message = 'Unknown plan step.'


def rejected_runtime():
    from agents.user_query_agent import UserQueryAgent
    from models.schemas import AgentResult
    from services.query_workflow_service import QueryWorkflowService
    class BadPlanner:
        async def run(self, *, query_result):
            original = QueryPlanner().plan(query_result.data['intent'])
            bad = original.model_copy(update={'steps':steps(StepName.MARKETING_GENERATION)})
            return AgentResult(agent_name='planner',success=True,data={'execution_plan':bad})
    class ForbiddenGraph:
        calls = 0
        async def execute(self,*args,**kwargs):
            self.calls += 1
            pytest.fail('Rejected plan must never start Graph')
    class ForbiddenReader:
        async def get_user_profile(self,*args): pytest.fail('Context must not run before admission')
    graph = ForbiddenGraph()
    return QueryWorkflowService(query_agent=UserQueryAgent(),planner_agent=BadPlanner(),
        graph_executor=graph,memory_reader=ForbiddenReader()),graph


def test_guard_failure_stops_context_and_graph():
    from models.workflow_request import WorkflowRequest
    from services.query_workflow_service import WorkflowError
    service, graph = rejected_runtime()
    with pytest.raises(WorkflowError) as caught:
        asyncio.run(service.execute(WorkflowRequest(message='推荐手机')))
    assert caught.value.code == 'PLAN_VALIDATION_FAILED' and caught.value.stage == 'PLANNER'
    assert caught.value.cause_code == 'MISSING_PRODUCT_DEPENDENCY'
    assert caught.value.plan_guard_result.violations and graph.calls == 0


def test_http_plan_failure_correct_category_and_trace():
    from routers.workflow_chat import create_workflow_chat_app
    from services.workflow_api_service import WorkflowAPIService
    from fastapi.testclient import TestClient
    service, graph = rejected_runtime()
    service.memory_reader = None  # API explicitly disallows private-memory ports.
    response = TestClient(create_workflow_chat_app(WorkflowAPIService(service))).post(
        '/workflow/chat',json={'query':'推荐手机'})
    assert response.status_code == 503
    body = response.json()
    assert not body['success'] and body['error_code'] == 'PLANNER_ERROR'
    assert body['response'] is None and body['trace']['error_stage'] == 'PLANNER'
    assert body['trace']['plan_steps'] == [] and graph.calls == 0


def test_validator_program_exception_not_wrapped_or_executed(monkeypatch):
    from services.query_workflow_service import ExecutionPlanGuard
    from models.workflow_request import WorkflowRequest
    def broken(*args): raise RuntimeError('validator_program_error')
    monkeypatch.setattr(ExecutionPlanGuard,'validate',broken)
    service,graph = rejected_runtime()
    with pytest.raises(RuntimeError,match='validator_program_error'):
        asyncio.run(service.execute(WorkflowRequest(message='推荐手机')))
    assert graph.calls == 0
