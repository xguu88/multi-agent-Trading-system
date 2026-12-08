"""Step12 isolated DI + real Guard/V2 Graph, synthetic capability ports only."""
import asyncio
import json
from copy import deepcopy
from unittest.mock import patch
import pytest
from pydantic import ValidationError
from agents.llm_planner_agent import LLMPlannerAgent
from models.llm_plan_schema import LLMPlanError, LLMPlanProposal, parse_llm_plan, proposal_schema
from models.planner_runtime_config import PlannerRuntimeConfig
from models.planner_schema import ExecutionPlan
from models.capability_execution_plan import ExecutionPlanV2
from models.query_intent_schema import ValidatedUserIntent, ClarificationResult
from models.schemas import ProductRecResult, InventoryResult, MarketingCopyResult
from models.workflow_response import WorkflowResponse
from orchestrator.capability_graph_state import CapabilityExecutionContext
from orchestrator.capability_graph_executor import CapabilityGraphExecutor
from services.llm_client import FakeLLMClient, LLMClient, LLMAPIError
from services.planner_guard import PlannerGuard
from services.planner_selection import PlannerSelectionService
from services.query_planner import QueryPlanner
from services.workflow_capability_definitions import build_default_registry, build_execution_registry
from services.workflow_response_guard import WorkflowResponseGuard
from tests.test_capability_execution import FakePort

NAMES=('product_retrieval','inventory_check','marketing_generation')


def intent():
    return ValidatedUserIntent(raw_query='推荐5000以内手机',effective_query='推荐5000以内手机',
        categories=['手机'],price_max=5000,confidence=1.0,source='RULE')


def snapshot(): return build_default_registry().freeze()


def proposal(names=NAMES, task='recommend'):
    return {'task_type':task,'steps':[{'capability':n,'purpose':'synthetic_test'} for n in names]}


def agent(value=None, error=None): return LLMPlannerAgent(FakeLLMClient(proposal() if value is None else value,error=error))


def admit(value=None): return PlannerGuard().validate_llm_plan(proposal() if value is None else value,intent(),snapshot())


def execute_fake(value=None, *, product=None):
    ports=(product or FakePort('product'),FakePort('inventory'),FakePort('marketing'))
    registry=build_execution_registry(product_adapter=ports[0],inventory_adapter=ports[1],marketing_adapter=ports[2])
    executor=CapabilityGraphExecutor(registry)
    planner=agent(value)
    selector=PlannerSelectionService(config=PlannerRuntimeConfig(use_llm_planner=True),llm_agent=planner)
    async def run():
        plan=await selector.plan(intent(),executor.snapshot)
        state=await executor.execute(plan,context=CapabilityExecutionContext(intent=intent()))
        return plan,state
    return asyncio.run(run()),ports,planner


def response_guard(state):
    products=ProductRecResult.model_validate(state.results['products'].payload).products
    inventory=InventoryResult.model_validate(state.results['inventory'].payload)
    marketing=MarketingCopyResult.model_validate(state.results['marketing'].payload)
    response=WorkflowResponse(products=products,inventory_status=inventory.stock_states,marketing=marketing.copies)
    return WorkflowResponseGuard(ranked_candidates=products,top_k=10).validate(response)


def test_proposal_only_agent_no_plan_execution():
    instance=agent()
    with patch.object(CapabilityGraphExecutor,'execute',side_effect=AssertionError('execution from Agent')):
        value=asyncio.run(instance.propose_capabilities(intent(),snapshot()))
    assert isinstance(value,LLMPlanProposal) and not isinstance(value,ExecutionPlanV2)
    assert tuple(s.capability for s in value.steps)==NAMES and instance.client.call_count==1


def test_dynamic_schema_enum_and_snapshot_required():
    snap=snapshot()
    assert set(proposal_schema(snap)['$defs']['LLMPlanStep']['properties']['capability']['enum'])==set(NAMES)
    with pytest.raises(ValidationError): LLMPlanProposal.model_validate_json(json.dumps(proposal()))
    value=parse_llm_plan(proposal(),snap)
    with pytest.raises(ValidationError): value.task_type='reject'
    assert isinstance(value.steps,tuple)


@pytest.mark.parametrize('value,code',[
    ('not json','PLANNER_JSON_INVALID'),
    ({'task_type':'recommend','steps':[],'price_max':1},'PLANNER_SCHEMA_INVALID'),
    ({'task_type':'recommend','steps':[{'capability':1,'purpose':'test'}]},'PLANNER_SCHEMA_INVALID'),
    (proposal(('google_search',)),'PLANNER_UNKNOWN_CAPABILITY'),
    (proposal(('order_create',)),'PLANNER_FORBIDDEN_CAPABILITY'),
    ([], 'PLANNER_SCHEMA_INVALID')])
def test_agent_failure_explicit_single_call(value,code):
    instance=agent(value)
    with pytest.raises(LLMPlanError) as exc: asyncio.run(instance.propose_capabilities(intent(),snapshot()))
    assert exc.value.code==code and exc.value.stage=='PLANNER' and instance.client.call_count==1


@pytest.mark.parametrize('error',[TimeoutError('PRIVATE_SENTINEL'),LLMAPIError('PRIVATE_SENTINEL')])
def test_client_failure_no_rule_fallback_or_sensitive_logs(error,capsys):
    instance=agent(error=error)
    with patch.object(QueryPlanner,'plan',side_effect=AssertionError('rule fallback')):
        with pytest.raises(LLMPlanError,match='PLANNER_CLIENT_UNAVAILABLE'):
            asyncio.run(instance.propose_capabilities(intent(),snapshot()))
    assert instance.client.call_count==1 and 'PRIVATE_SENTINEL' not in capsys.readouterr().out


def test_unknown_client_program_error_not_empty_plan():
    with pytest.raises(RuntimeError,match='diagnostic'):
        asyncio.run(agent(error=RuntimeError('diagnostic')).propose_capabilities(intent(),snapshot()))


@pytest.mark.parametrize('names,code',[
    (('product_retrieval','marketing_generation'),'PLANNER_MISSING_DEPENDENCY'),
    (('marketing_generation',),'PLANNER_MISSING_DEPENDENCY'),
    (('inventory_check','product_retrieval','marketing_generation'),'PLANNER_MISSING_DEPENDENCY'),
    (('product_retrieval',),'PLANNER_MISSING_DEPENDENCY'),
    (('product_retrieval','product_retrieval','inventory_check','marketing_generation'),'PLANNER_DUPLICATE_CAPABILITY'),
    (('google_search',),'PLANNER_UNKNOWN_CAPABILITY'),
    (('order_create',),'PLANNER_FORBIDDEN_CAPABILITY'),
    (('payment',),'PLANNER_FORBIDDEN_CAPABILITY'),
    ((), 'PLANNER_EMPTY_PLAN')])
def test_guard_failure_no_plan(names,code):
    result=admit(proposal(names))
    assert not result.success and result.validated_plan is None
    assert result.error_code==code and result.violations[0].code==code


def test_guard_success_runs_old_guard_and_v2_checks():
    from services.execution_plan_guard import ExecutionPlanGuard
    old=ExecutionPlanGuard.validate
    with patch.object(ExecutionPlanGuard,'validate',autospec=True,side_effect=old) as checked:
        result=admit()
    assert result.success and checked.call_count==1
    assert isinstance(result.validated_plan,ExecutionPlanV2)
    assert result.metadata.checks==('REGISTRY','DEPENDENCY','EXECUTION_PLAN_GUARD','CAPABILITY_V2')
    assert tuple(c.capability_name for c in result.validated_plan.capabilities)==NAMES


def test_guard_does_not_mutate_proposal_or_intent():
    value=proposal();before=deepcopy(value);data=intent();dump=data.model_dump()
    result=PlannerGuard().validate_llm_plan(value,data,snapshot())
    assert result.success and value==before and data.model_dump()==dump


def test_constructed_unknown_capability_is_revalidated():
    from models.llm_plan_schema import LLMPlanStep
    forged=LLMPlanProposal.model_construct(task_type='recommend',steps=(
        LLMPlanStep.model_construct(capability='google_search',purpose='test'),))
    assert admit(forged).error_code=='PLANNER_UNKNOWN_CAPABILITY'


def test_clarification_never_builds_plan():
    result=admit(proposal((),task='clarification'))
    assert result.needs_clarification and result.validated_plan is None
    data=ClarificationResult(raw_query='?',effective_query='?',confidence=0.0,source='RULE',
        reason='unknown_category',clarification_question='请选择类别')
    assert not PlannerGuard().validate_llm_plan(proposal(),data,snapshot()).success


def test_memory_and_parameters_rejected_before_llm():
    instance=agent()
    with pytest.raises(LLMPlanError,match='INVALID_ARGUMENT'):
        asyncio.run(instance.run(intent=intent(),capability_snapshot=snapshot(),memory={'private':'no'}))
    assert instance.client.call_count==0


def test_prompt_only_confirmed_intent_and_snapshot_no_memory():
    class Inspect(LLMClient):
        async def generate_json(self,system_prompt,user_prompt):
            user=json.loads(user_prompt)
            assert set(user)=={'intent','registry_version','manifest_hash','capabilities'}
            assert user['intent']['price_max']==5000
            assert not {'raw_query','effective_query','session_memory','user_profile','user_id'} & set(user['intent'])
            assert '禁止' in system_prompt
            return proposal()
    assert asyncio.run(LLMPlannerAgent(Inspect()).propose_capabilities(intent(),snapshot()))


def test_default_rule_mode_unchanged_and_does_not_call_llm():
    instance=agent()
    service=PlannerSelectionService(rule_planner=QueryPlanner(),llm_agent=instance)
    value=asyncio.run(service.plan(intent(),snapshot()))
    assert isinstance(value,ExecutionPlan) and instance.client.call_count==0
    assert value==QueryPlanner().plan(intent())


@pytest.mark.parametrize('change',[{'use_llm_planner':'false'},{'use_llm_planner':1},{'memory':{}}])
def test_config_strict(change):
    with pytest.raises(ValidationError): PlannerRuntimeConfig(**change)


def test_enabled_without_llm_refuses_startup():
    with pytest.raises(LLMPlanError,match='DEPENDENCY_MISSING'):
        PlannerSelectionService(config=PlannerRuntimeConfig(use_llm_planner=True),rule_planner=QueryPlanner())


def test_llm_rejected_plan_no_rule_fallback():
    service=PlannerSelectionService(config=PlannerRuntimeConfig(use_llm_planner=True),llm_agent=agent(proposal(('google_search',))))
    with patch.object(QueryPlanner,'plan',side_effect=AssertionError('fallback')):
        with pytest.raises(LLMPlanError,match='UNKNOWN_CAPABILITY'): asyncio.run(service.plan(intent(),snapshot()))


def test_full_admitted_v2_executes_with_evidence_and_response_guard():
    (plan,state),ports,instance=execute_fake()
    assert state.error is None and len(state.evidence)==3 and response_guard(state).success
    assert [len(p.calls) for p in ports]==[1,1,1] and instance.client.call_count==1
    assert plan.registry_version==state.registry_version and plan.manifest_hash==state.manifest_hash


def test_capability_failure_stops_next_nodes_not_planning_success():
    (_,state),ports,_=execute_fake(product=FakePort('product',error=ConnectionError('private')))
    assert state.error is not None and [len(p.calls) for p in ports]==[1,0,0]
    assert len(state.evidence)==1 and state.evidence[0].status=='FAILED'
