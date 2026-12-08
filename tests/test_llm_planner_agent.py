import asyncio
from copy import deepcopy
from unittest.mock import patch
import pytest
from pydantic import ValidationError
from agents.llm_planner_agent import LLMPlannerAgent, LLMPlannerError
from models.llm_planner_schema import PlannerProposal
from models.query_intent_schema import ValidatedUserIntent
from services.llm_client import FakeLLMClient, LLMAPIError

PAYLOAD=dict(proposal_id='test_plan',task_type='recommend',required_capabilities=[
    'PRODUCT_RETRIEVAL','INVENTORY_CHECK','MARKETING_GENERATION'],optional_capabilities=[],
    need_clarification=False,clarification_reason=None,reasoning_summary='查商品、查库存、写文案')
INTENT=ValidatedUserIntent(raw_query='5000以内手机',effective_query='5000以内手机',
    categories=['手机'],price_max=5000,confidence=1.0,source='RULE')


def run(payload=PAYLOAD,error=None):
    client=FakeLLMClient(payload,error=error)
    result=asyncio.run(LLMPlannerAgent(client).run(intent=INTENT))
    assert client.call_count==1
    return result


def test_valid_proposal_only_not_execution_plan():
    result=run()
    assert result.success and isinstance(result.data['proposal'],PlannerProposal)
    assert set(result.data)=={'proposal','observation'}
    assert result.agent_name=='llm_planner'


@pytest.mark.parametrize('payload,code',[('hello','LLM_PLAN_JSON_INVALID'),
    ({'unknown':1},'LLM_PLAN_SCHEMA_INVALID'),('[]','LLM_PLAN_SCHEMA_INVALID')])
def test_json_schema_errors(payload,code):
    result=run(payload)
    assert not result.success and result.error_code==code and 'proposal' not in result.data


@pytest.mark.parametrize('error,code',[(TimeoutError('private'),'LLM_PLAN_TIMEOUT'),
    (LLMAPIError('private'),'LLM_PLAN_API_ERROR')])
def test_external_failure(error,code):
    result=run(error=error)
    assert result.error_code==code and 'private' not in result.model_dump_json()


@pytest.mark.parametrize('change',[{'required_capabilities':[['PRODUCT_RETRIEVAL']]},
    {'required_capabilities':['product_retrieval']},{'required_capabilities':['https://bad']},
    {'required_capabilities':['PRODUCT_RETRIEVAL']*11},{'need_clarification':1},
    {'price_max':1},{'reasoning_summary':'x'*513}])
def test_strict_schema(change):
    assert run({**PAYLOAD,**change}).error_code=='LLM_PLAN_SCHEMA_INVALID'


@pytest.mark.parametrize('cap',['ORDER_CREATE','PAYMENT','COMPARISON','REFUND','DELETE','PRODUCT_SEARCH'])
def test_unknown_well_formatted_names_reach_guard(cap):
    result=run({**PAYLOAD,'required_capabilities':[cap]})
    assert result.success and result.data['proposal'].required_capabilities==[cap]


def test_unknown_error_retains_cause_without_rule_fallback(capsys):
    cause=RuntimeError('secret sentinel')
    with patch('services.query_planner.QueryPlanner.plan',side_effect=AssertionError('fallback')) as fallback:
        with pytest.raises(LLMPlannerError) as caught:run(error=cause)
        fallback.assert_not_called()
    assert caught.value.code=='LLM_PLAN_UNKNOWN_ERROR' and caught.value.__cause__ is cause
    assert 'secret sentinel' not in capsys.readouterr().out


def test_propose_typed_and_failure():
    assert isinstance(asyncio.run(LLMPlannerAgent(FakeLLMClient(PAYLOAD)).propose(INTENT)),PlannerProposal)
    with pytest.raises(LLMPlannerError):asyncio.run(LLMPlannerAgent(FakeLLMClient('hello')).propose(INTENT))


def test_input_unchanged_and_no_executable_dependencies():
    before=deepcopy(INTENT.model_dump())
    with patch('services.planner_guard.PlanBuilder.build',side_effect=AssertionError('execution')):
        assert run().success
    assert INTENT.model_dump()==before


def test_frozen_and_extra_forbid():
    value=PlannerProposal.model_validate(PAYLOAD)
    with pytest.raises(ValidationError):value.reasoning_summary='changed'
    with pytest.raises(ValidationError):PlannerProposal.model_validate({**PAYLOAD,'function':'exec'})


def test_cancellation_propagates():
    class Client(FakeLLMClient):
        async def generate_json(self,*args):raise asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):asyncio.run(LLMPlannerAgent(Client()).run(intent=INTENT))
