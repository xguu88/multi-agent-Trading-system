"""Pure Fake client tests; use --noconftest to exclude storage fixtures."""
import asyncio
import json
from copy import deepcopy
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from agents.base_agent import BaseAgent
from agents.llm_intent_agent import LLMIntentAdapter, LLMIntentAgent, LLMIntentError
from models.llm_intent_schema import HardConstraints, LLMIntentObservation, LLMIntentProposal
from models.query_intent_schema import NaturalLanguageRequest
from services.llm_client import FakeLLMClient, LLMAPIError, LLMClient


PAYLOAD = {'task_type': 'recommend', 'categories': ['phone'],
           'hard_constraints': {'price_max': 5000}}
REQUEST = NaturalLanguageRequest(message='预算5000以内手机')


def run(response=PAYLOAD, *, error=None):
    client = FakeLLMClient(response, error=error)
    agent = LLMIntentAgent(client)
    assert isinstance(agent, BaseAgent)
    result = asyncio.run(agent.run(request=REQUEST, case_id='synthetic_001'))
    assert client.call_count == 1
    return result


@pytest.mark.parametrize('value', [PAYLOAD, json.dumps(PAYLOAD)])
def test_valid_proposal(value):
    result = run(value)
    assert result.agent_name == 'llm_intent' and result.success
    proposal = result.data['proposal']
    assert isinstance(proposal, LLMIntentProposal)
    assert proposal.categories == ['phone'] and proposal.hard_constraints.price_max == 5000
    assert proposal.confidence == 0.0 and proposal.source == 'LLM'
    assert result.data['observation'].model_dump() == {
        'case_id': 'synthetic_001', 'json_valid': True, 'schema_valid': True,
        'error_code': None, 'proposal_available': True}


def test_typed_propose_entry():
    assert isinstance(asyncio.run(LLMIntentAgent(FakeLLMClient(PAYLOAD)).propose(REQUEST)), LLMIntentProposal)


@pytest.mark.parametrize('value', ['hello', '{', '```json\n{}\n```'])
def test_json_error(value):
    result = run(value)
    assert not result.success and result.error_code == 'LLM_JSON_INVALID'
    assert 'proposal' not in result.data
    assert result.data['observation'].json_valid is False
    assert result.data['observation'].schema_valid is None


@pytest.mark.parametrize('value', [{'xxx': 123}, {}, [], '[]', 'null', '123', '"hello"'])
def test_invalid_schema_and_top_level(value):
    result = run(value)
    assert not result.success and result.error_code == 'LLM_SCHEMA_INVALID'
    assert result.data['observation'].json_valid is True
    assert result.data['observation'].schema_valid is False


@pytest.mark.parametrize('change', [
    {'categories': [123]}, {'categories': [' ']}, {'categories': 'phone'},
    {'hard_constraints': {'price_max': -100}},
    {'hard_constraints': {'price_max': '5000'}},
    {'hard_constraints': {'price_max': True}},
    {'hard_constraints': {'price_max': float('inf')}},
    {'hard_constraints': {'price_min': 6000, 'price_max': 5000}},
    {'hard_constraints': {'brands': ['Apple'], 'excluded_brands': ['apple']}},
    {'hard_constraints': {'brands': [' ']}},
    {'hard_constraints': {'unexpected': 1}},
    {'source': 'RULE'}, {'confidence': 1.1}, {'confidence': '0.5'},
    {'need_clarification': 1}, {'need_clarification': True},
    {'task_type': 'purchase'}, {'extra': 'sensitive'},
])
def test_strict_schema(change):
    value = deepcopy(PAYLOAD)
    value.update(change)
    assert run(value).error_code == 'LLM_SCHEMA_INVALID'


def test_soft_preferences_and_occasion_not_hard_filters():
    value = {**PAYLOAD, 'soft_preferences': ['轻薄', 'gaming'], 'occasion': ['travel']}
    proposal = run(value).data['proposal']
    intent = LLMIntentAdapter(category_mapping={'phone': '手机'}).convert(proposal, REQUEST)
    assert intent.positive_features == [] and intent.occasion is None
    assert intent.price_max == 5000 and intent.categories == ['手机']
    assert proposal.soft_preferences == ['轻薄', 'gaming'] and proposal.occasion == ['travel']
    assert intent.raw_query == intent.effective_query == REQUEST.message


def test_brand_negative_preserved():
    value = {**PAYLOAD, 'hard_constraints': {'excluded_brands': ['Apple'], 'price_max': 5000}}
    intent = LLMIntentAdapter(category_mapping={'phone': '手机'}).convert(run(value).data['proposal'], REQUEST)
    assert intent.excluded_brands == ['Apple'] and intent.brands == []


@pytest.mark.parametrize('change,code', [
    ({'categories': ['unsupported']}, 'INTENT_ADAPTER_CATEGORY_UNMAPPED'),
    ({'negative_constraints': ['不要塑料机身']}, 'INTENT_ADAPTER_NEGATIVE_UNMAPPED'),
    ({'task_type': 'unknown'}, 'INTENT_ADAPTER_NON_ACTIONABLE'),
    ({'task_type': 'clarification', 'need_clarification': True, 'clarification_reason': '预算冲突'},
     'INTENT_ADAPTER_NON_ACTIONABLE'),
])
def test_adapter_refuses_unmapped(change, code):
    proposal = run({**PAYLOAD, **change}).data['proposal']
    with pytest.raises(ValueError, match=code):
        LLMIntentAdapter(category_mapping={'phone': '手机'}).convert(proposal, REQUEST)


@pytest.mark.parametrize('error,code', [(TimeoutError('private'), 'LLM_TIMEOUT'),
                                       (LLMAPIError('private'), 'LLM_API_ERROR')])
def test_known_external_errors(error, code):
    result = run(error=error)
    assert not result.success and result.error_code == code
    assert result.data['observation'].json_valid is None
    assert 'private' not in result.model_dump_json()


def test_unknown_error_propagates_without_parser_fallback(capsys):
    cause = RuntimeError('sensitive sentinel')
    with patch('services.query_parser.QueryParser.parse', side_effect=AssertionError('Parser called')) as parser:
        with pytest.raises(LLMIntentError) as caught:
            run(error=cause)
        parser.assert_not_called()
    assert caught.value.code == 'UNKNOWN_ERROR' and caught.value.__cause__ is cause
    assert caught.value.observation.error_code == 'UNKNOWN_ERROR'
    assert 'sensitive sentinel' not in capsys.readouterr().out


def test_typed_failure_has_no_empty_proposal():
    with pytest.raises(LLMIntentError, match='LLM_JSON_INVALID'):
        asyncio.run(LLMIntentAgent(FakeLLMClient('hello')).propose(REQUEST))


def test_observation_cannot_save_sensitive_fields():
    observation = run().data['observation']
    assert set(observation.model_dump()) == {'case_id', 'json_valid', 'schema_valid', 'error_code', 'proposal_available'}
    with pytest.raises(ValidationError):
        LLMIntentObservation(**observation.model_dump(), query='private')
    with pytest.raises(ValidationError):
        LLMIntentObservation(case_id='x', json_valid=None, schema_valid=True,
                             error_code=None, proposal_available=True)


def test_no_credential_or_network_and_no_real_client():
    with pytest.raises(TypeError):
        LLMClient()
    with patch('socket.create_connection', side_effect=AssertionError('Network prohibited')):
        assert run().success


def test_model_construct_cannot_bypass_validation():
    request = NaturalLanguageRequest.model_construct(message=' ')
    client = FakeLLMClient(PAYLOAD)
    result = asyncio.run(LLMIntentAgent(client).run(request=request))
    assert result.error_code == 'LLM_SCHEMA_INVALID' and client.call_count == 0


def test_clarification_is_proposal_not_execution_authorization():
    value = {**PAYLOAD, 'task_type': 'clarification', 'need_clarification': True,
             'clarification_reason': '预算需要确认'}
    assert run(value).data['proposal'].need_clarification


def test_schema_frozen_and_extra_forbidden():
    proposal = LLMIntentProposal.model_validate(PAYLOAD)
    with pytest.raises(ValidationError):
        proposal.task_type = 'unknown'
    with pytest.raises(ValidationError):
        HardConstraints(brands=['Apple'], extra=1)


def test_concurrent_observations_are_request_local():
    async def concurrent():
        agent = LLMIntentAgent(FakeLLMClient(PAYLOAD))
        values = await asyncio.gather(*(agent.run(request=REQUEST, case_id=f'case_{i}') for i in range(8)))
        assert agent.client.call_count == 8
        assert [v.data['observation'].case_id for v in values] == [f'case_{i}' for i in range(8)]
    asyncio.run(concurrent())


def test_prompt_is_extraction_only_and_query_remains_complete():
    class InspectClient(LLMClient):
        async def generate_json(self, system_prompt, user_prompt):
            assert '不要生成商品' in system_prompt and '不要补充用户未表达的事实' in system_prompt
            assert user_prompt == '需求' * 995 + '预算5000以内'
            return deepcopy(PAYLOAD)
    query = '需求' * 995 + '预算5000以内'
    assert asyncio.run(LLMIntentAgent(InspectClient()).run(
        request=NaturalLanguageRequest(message=query))).success


def test_cancellation_not_converted_to_api_error():
    class CancelClient(LLMClient):
        async def generate_json(self, system_prompt, user_prompt):
            raise asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(LLMIntentAgent(CancelClient()).run(request=REQUEST))
