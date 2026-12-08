"""Step3 pure admission tests: no storage, network, Agent business execution."""
import asyncio
from copy import deepcopy
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from agents.llm_intent_agent import LLMIntentAdapter, LLMIntentAgent
from models.intent_guard_result import (
    IntentGuardObservation, IntentGuardResult, IntentMetadata, IntentValidationError,
)
from models.llm_intent_schema import LLMIntentProposal
from models.query_intent_schema import NaturalLanguageRequest
from services.intent_guard import CategoryRegistry, IntentGuard
from services.llm_client import FakeLLMClient


BASE = {'task_type': 'recommend', 'categories': ['phone'],
        'hard_constraints': {'price_max': 5000}}
REQUEST = NaturalLanguageRequest(message='预算5000以内的手机')


def validate(changes=None):
    value = deepcopy(BASE)
    value.update(changes or {})
    return IntentGuard().validate(value, REQUEST, case_id='synthetic_guard')


def assert_rejected(result, cause):
    assert not result.success and result.validated_intent is None and result.metadata is None
    assert result.error_code == 'INTENT_GUARD_FAILED'
    assert cause in [v.code for v in result.violations]
    assert not result.observation.guard_pass


def test_valid_proposal():
    result = IntentGuard().validate(LLMIntentProposal.model_validate(BASE), REQUEST)
    assert result.success and result.error_code is None and result.violations == []
    assert result.validated_intent.categories == ['手机']
    assert result.validated_intent.price_max == 5000
    assert result.validated_intent.raw_query == result.validated_intent.effective_query == REQUEST.message
    assert result.observation.proposal_available and result.observation.guard_pass


@pytest.mark.parametrize('category', ['xxx', 'iphone', 'Phone', '手机', ' phone'])
def test_no_category_alias_guessing(category):
    assert_rejected(validate({'categories': [category]}), 'UNKNOWN_CATEGORY')


def test_empty_recommend_category_rejected():
    assert_rejected(validate({'categories': []}), 'UNKNOWN_CATEGORY')


@pytest.mark.parametrize('hard', [
    {'price_min': 5000, 'price_max': 3000}, {'price_min': -1}, {'price_max': -100},
    {'price_min': float('nan')}, {'price_max': float('inf')},
    {'price_max': float('-inf')}, {'price_min': True}, {'price_max': False},
    {'price_max': '5000'},
])
def test_invalid_prices_rejected(hard):
    assert_rejected(validate({'hard_constraints': hard}), 'INVALID_PRICE_CONSTRAINT')


@pytest.mark.parametrize('hard', [{'price_min': 0, 'price_max': 0},
                                 {'price_min': 3000.5, 'price_max': 5000.5},
                                 {'price_min': None, 'price_max': None}])
def test_valid_prices(hard):
    result = validate({'hard_constraints': hard})
    assert result.success
    assert result.validated_intent.price_min == hard['price_min']
    assert result.validated_intent.price_max == hard['price_max']


@pytest.mark.parametrize('brand', ['Apple', 'apple', 'APPLE'])
def test_conflicting_brands(brand):
    assert_rejected(validate({'hard_constraints': {'brands': ['Apple'], 'excluded_brands': [brand]}}),
                    'CONFLICTING_BRAND_CONSTRAINT')


def test_brand_fields_strictly_mapped():
    result = validate({'hard_constraints': {'brands': ['小米'], 'excluded_brands': ['Apple']}})
    assert result.success and result.validated_intent.brands == ['小米']
    assert result.validated_intent.excluded_brands == ['Apple']


def test_soft_preferences_and_occasion_preserved_separately():
    result = validate({'soft_preferences': ['lightweight', 'gaming'], 'occasion': ['travel']})
    assert result.success and result.validated_intent.positive_features == []
    assert result.validated_intent.negative_features == [] and result.validated_intent.occasion is None
    assert result.metadata == IntentMetadata(soft_preferences=['lightweight', 'gaming'], occasion=['travel'])


def test_free_form_negative_constraints_not_silently_dropped():
    assert_rejected(validate({'negative_constraints': ['不要塑料机身']}), 'UNMAPPABLE_NEGATIVE_CONSTRAINT')


@pytest.mark.parametrize('change', [
    {'need_clarification': True},
    {'need_clarification': True, 'clarification_reason': '确认预算'},
    {'task_type': 'clarification'},
    {'need_clarification': False, 'clarification_reason': '确认预算'},
    {'task_type': 'clarification', 'need_clarification': True, 'clarification_reason': ' '},
    {'need_clarification': 1},
])
def test_invalid_clarification_states(change):
    assert_rejected(validate(change), 'INVALID_CLARIFICATION_STATE')


def test_valid_clarification_not_executable():
    result = validate({'task_type': 'clarification', 'categories': [],
                       'need_clarification': True, 'clarification_reason': '请明确预算'})
    assert not result.success and result.needs_clarification
    assert result.validated_intent is None and result.error_code == 'INTENT_NEEDS_CLARIFICATION'
    assert result.clarification_reason == '请明确预算'
    assert result.observation.guard_pass is False


@pytest.mark.parametrize('task,cause', [('unknown', 'UNSUPPORTED_TASK'), ('order', 'INVALID_TASK_TYPE'),
                                      ('purchase', 'INVALID_TASK_TYPE')])
def test_task_rejection(task, cause):
    assert_rejected(validate({'task_type': task}), cause)


@pytest.mark.parametrize('change', [{'extra': 'sensitive'}, {'categories': [123]},
                                  {'hard_constraints': {'extra': 1}}, {'confidence': '0.5'}])
def test_schema_errors(change):
    assert_rejected(validate(change), 'INVALID_PROPOSAL_SCHEMA')


def test_model_construct_cannot_bypass_price_checks():
    payload = deepcopy(BASE)
    payload['hard_constraints'] = {'price_min': 5000, 'price_max': 3000}
    unsafe = LLMIntentProposal.model_construct(**payload)
    assert_rejected(IntentGuard().validate(unsafe, REQUEST), 'INVALID_PRICE_CONSTRAINT')


@pytest.mark.parametrize('level', ['proposal', 'hard_constraints'])
def test_unknown_instance_fields_not_discarded(level):
    proposal = LLMIntentProposal.model_validate(BASE)
    value = proposal if level == 'proposal' else proposal.hard_constraints
    value.__dict__['unexpected'] = 'private sentinel'
    assert_rejected(IntentGuard().validate(proposal, REQUEST), 'INVALID_PROPOSAL_SCHEMA')


def test_proposal_not_mutated():
    proposal = LLMIntentProposal.model_validate({**BASE, 'soft_preferences': ['lightweight']})
    before = deepcopy(proposal.model_dump())
    result = IntentGuard().validate(proposal, REQUEST)
    result.metadata.soft_preferences.append('gaming')
    assert proposal.model_dump() == before


@pytest.mark.parametrize('change', [{'categories': ['phone', 'phone']},
                                  {'hard_constraints': {'brands': ['Apple', 'apple']}},
                                  {'soft_preferences': ['lightweight', 'lightweight']},
                                  {'soft_preferences': [' lightweight']}])
def test_no_silent_deduplication_or_trimming(change):
    assert_rejected(validate(change), 'INVALID_TERM_CONSTRAINT')


def test_guard_does_not_use_parser_or_execute_business():
    with patch('services.query_parser.QueryParser.parse', side_effect=AssertionError('Parser forbidden')) as parser:
        assert_rejected(validate({'categories': ['xxx']}), 'UNKNOWN_CATEGORY')
        assert validate().success
        parser.assert_not_called()


def test_adapter_must_use_guard():
    adapter = LLMIntentAdapter(category_mapping={'phone': '手机'})
    with patch.object(IntentGuard, 'validate', wraps=IntentGuard(CategoryRegistry({'phone': '手机'})).validate) as guard:
        assert adapter.convert(LLMIntentProposal.model_validate(BASE), REQUEST).categories == ['手机']
        assert guard.call_count == 1


def test_adapter_returns_metadata_and_stable_failure():
    adapter = LLMIntentAdapter(category_mapping={'phone': '手机'})
    result = adapter.convert_with_metadata(LLMIntentProposal.model_validate({**BASE,
        'soft_preferences': ['lightweight']}), REQUEST, case_id='metadata_case')
    assert result.metadata.soft_preferences == ['lightweight']
    with pytest.raises(IntentValidationError) as caught:
        adapter.convert(LLMIntentProposal.model_validate({**BASE, 'categories': ['iphone']}), REQUEST)
    assert caught.value.error_code == 'INTENT_GUARD_FAILED'
    assert caught.value.cause_code == 'UNKNOWN_CATEGORY'
    assert caught.value.result.validated_intent is None


def test_fake_agent_to_guard_end_to_end():
    client = FakeLLMClient({**BASE, 'soft_preferences': ['lightweight']})
    proposal = asyncio.run(LLMIntentAgent(client).propose(REQUEST))
    result = IntentGuard().validate(proposal, REQUEST)
    assert result.success and result.metadata.soft_preferences == ['lightweight']
    assert client.call_count == 1


def test_unknown_program_error_propagates():
    cause = RuntimeError('private sentinel')
    with patch.object(IntentGuard, '_convert', side_effect=cause):
        with pytest.raises(RuntimeError) as caught:
            validate()
    assert caught.value is cause


def test_observation_does_not_save_sensitive_input(capsys):
    request = NaturalLanguageRequest(message='private query sentinel')
    result = IntentGuard().validate(LLMIntentProposal.model_validate(BASE), request)
    assert set(result.observation.model_dump()) == {'case_id', 'proposal_available', 'guard_pass', 'error_code'}
    assert 'private query sentinel' not in result.observation.model_dump_json()
    assert 'private query sentinel' not in capsys.readouterr().out
    with pytest.raises(ValidationError):
        IntentGuardObservation(**result.observation.model_dump(), query='private')


def test_result_schema_strict_and_failure_cannot_contain_intent():
    result = validate()
    with pytest.raises(ValidationError):
        IntentGuardResult.model_validate({**result.model_dump(), 'success': False})
    with pytest.raises(ValidationError):
        IntentGuardResult.model_validate({**result.model_dump(), 'unknown': 1})
    with pytest.raises(ValidationError):
        IntentGuardResult.model_validate({**result.model_dump(), 'success': 1})
    with pytest.raises(ValidationError):
        result.success = False


def test_validated_intent_forgery_rejected_by_result():
    result = validate()
    payload = result.model_dump()
    payload['validated_intent']['positive_features'] = ['lightweight']
    with pytest.raises(ValidationError):
        IntentGuardResult.model_validate(payload)


@pytest.mark.parametrize('mapping', [{}, {'iphone': ''}, {'phone': ' 手机'},
                                  {'phone': '手机', 'mobile': '手机'}, {'phone': 123}])
def test_registry_configuration_errors(mapping):
    with pytest.raises(ValueError):
        CategoryRegistry(mapping)


def test_registry_is_readonly_and_does_not_autodetect_category():
    registry = CategoryRegistry()
    with pytest.raises(TypeError):
        registry.mapping['iphone'] = '手机'
    assert set(registry.mapping) == {'phone', 'laptop', 'tablet', 'headphone'}


def test_long_query_preserved():
    query = '需求' * 990 + '预算5000以内手机'
    request = NaturalLanguageRequest(message=query)
    result = IntentGuard().validate(LLMIntentProposal.model_validate(BASE), request)
    assert result.validated_intent.raw_query == result.validated_intent.effective_query == query


def test_invalid_request_cannot_generate_intent():
    request = NaturalLanguageRequest.model_construct(message=' ')
    assert_rejected(IntentGuard().validate(LLMIntentProposal.model_validate(BASE), request), 'INVALID_REQUEST')
