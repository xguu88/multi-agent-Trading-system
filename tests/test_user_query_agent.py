"""Stage 5.3 Agent boundary; run with --noconftest to avoid global storage fixtures."""
import asyncio
import ast
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from agents.base_agent import BaseAgent
from agents.user_query_agent import UserQueryAgent
from models.query_intent_schema import (
    ClarificationResult, NaturalLanguageRequest, ValidatedUserIntent,
)
from models.schemas import AgentResult
from services.query_parser import QueryParser


def run(message):
    return asyncio.run(UserQueryAgent().run(request=NaturalLanguageRequest(message=message)))


@pytest.mark.parametrize('message,categories', [
    ('旅行拍照手机，预算5000以内', ['手机']),
    ('推荐手机和耳机', ['手机', '耳机']),
    ('推荐耳机和手机和耳机', ['耳机', '手机']),
])
def test_valid_intent(message, categories):
    result = run(message)
    assert isinstance(result, AgentResult) and result.agent_name == 'user_query'
    assert result.success and not result.degraded and result.error_code is None
    assert result.latency_ms >= 0
    assert isinstance(result.data['intent'], ValidatedUserIntent)
    assert result.data['intent'].categories == categories
    assert result.data['intent'].raw_query == message


def test_budget_feature_and_occasion_are_parser_results():
    result = run('旅行拍照手机，预算5000以内')
    intent = result.data['intent']
    assert intent.price_max == 5000 and intent.price_min is None
    assert intent.positive_features == ['拍照'] and intent.occasion == '旅行'


def test_brand_exclusion():
    intent = run('不要Apple，预算5000以内手机').data['intent']
    assert intent.excluded_brands == ['Apple'] and intent.brands == []


@pytest.mark.parametrize('message,reason', [
    ('手机和耳机各一个，总预算5000', 'unsupported_bundle_budget'),
    ('推荐空气炸锅', 'unknown_category'),
    ('手机5000以上3000以内', 'price_conflict'),
    ('只要Apple手机，不要Apple', 'brand_conflict'),
])
def test_clarification_is_successful_parse_not_actionable_recommendation(message, reason):
    result = run(message)
    assert result.success and not result.degraded
    assert result.error_code == 'QUERY_NEEDS_CLARIFICATION'
    intent = result.data['intent']
    assert isinstance(intent, ClarificationResult)
    assert intent.reason == reason and intent.clarification_question
    assert json.loads(result.model_dump_json())['data']['intent']['reason'] == reason


@pytest.mark.parametrize('input_request,code', [
    ({'message': ''}, 'QUERY_EMPTY'),
    ({'message': ' \n\t '}, 'QUERY_EMPTY'),
    ({'message': 'x' * 2001}, 'QUERY_TOO_LONG'),
    ({'message': 123}, 'QUERY_PARSE_FAILED'),
    ({'message': None}, 'QUERY_PARSE_FAILED'),
    ({'message': '推荐手机', 'source': 'RULE'}, 'QUERY_PARSE_FAILED'),
    (None, 'QUERY_PARSE_FAILED'),
])
def test_input_errors_are_classified(input_request, code):
    class NeverParser:
        def parse(self, message):
            raise AssertionError('Invalid input must not reach Parser')
    result = asyncio.run(UserQueryAgent(parser=NeverParser()).run(request=input_request))
    assert not result.success and result.degraded and result.error_code == code
    assert 'intent' not in result.data and result.error


@pytest.mark.parametrize('message,code', [('', 'QUERY_EMPTY'), ('x' * 2001, 'QUERY_TOO_LONG')])
def test_unvalidated_model_construct_is_rechecked(message, code):
    result = asyncio.run(UserQueryAgent().run(
        request=NaturalLanguageRequest.model_construct(message=message)))
    assert result.error_code == code and not result.success


def test_parser_called_once_no_duplicate_interpretation():
    class RecordingParser:
        def __init__(self):
            self.calls = []
            self.result = QueryParser().parse('推荐手机')
        def parse(self, message):
            self.calls.append(message)
            return self.result
    parser = RecordingParser()
    agent = UserQueryAgent(parser=parser)
    assert isinstance(agent, BaseAgent) and agent.max_retries == 1
    result = asyncio.run(agent.run(request=NaturalLanguageRequest(message='推荐手机')))
    assert parser.calls == ['推荐手机']
    assert result.data['intent'] == parser.result


@pytest.mark.parametrize('exception', [RuntimeError('synthetic program error'),
                                       ValueError('synthetic unexpected parser error'),
                                       TypeError('synthetic parser bug')])
def test_parser_errors_have_stable_code_without_retry(exception, capsys):
    class BrokenParser:
        calls = 0
        def parse(self, message):
            self.calls += 1
            raise exception
    parser = BrokenParser()
    result = asyncio.run(UserQueryAgent(parser=parser).run(
        request=NaturalLanguageRequest(message='推荐手机')))
    assert not result.success and result.error_code == 'QUERY_PARSE_FAILED'
    assert 'intent' not in result.data
    assert result.data['error_type'] == type(exception).__name__
    assert str(exception) not in result.model_dump_json()
    captured = capsys.readouterr()
    assert type(exception).__name__ in captured.out + captured.err
    assert str(exception) not in captured.out + captured.err
    assert parser.calls == 1


@pytest.mark.parametrize('output', [None, {}, {'categories': ['手机']}, '手机'])
def test_bad_parser_output_does_not_become_intent(output):
    class BadParser:
        def parse(self, message):
            return output
    result = asyncio.run(UserQueryAgent(parser=BadParser()).run(
        request=NaturalLanguageRequest(message='推荐手机')))
    assert result.error_code == 'QUERY_PARSE_FAILED' and not result.success
    assert 'intent' not in result.data


def test_parser_validation_error_has_sanitized_failure():
    class InvalidParser:
        def parse(self, message):
            return ValidatedUserIntent(raw_query=message, effective_query=message,
                                       confidence=9.0, source='RULE')
    result = asyncio.run(UserQueryAgent(parser=InvalidParser()).run(
        request=NaturalLanguageRequest(message='推荐手机')))
    assert result.error_code == 'QUERY_PARSE_FAILED'
    assert result.data['error_type'] == 'ValidationError'


def test_mutated_output_model_is_revalidated():
    class MutatedParser:
        def parse(self, message):
            value = QueryParser().parse(message)
            value.categories.append(123)
            return value
    result = asyncio.run(UserQueryAgent(parser=MutatedParser()).run(
        request=NaturalLanguageRequest(message='推荐手机')))
    assert result.error_code == 'QUERY_PARSE_FAILED' and 'intent' not in result.data


def test_parser_cannot_rewrite_original_query():
    class ForeignParser:
        def parse(self, message):
            return QueryParser().parse('推荐耳机')
    result = asyncio.run(UserQueryAgent(parser=ForeignParser()).run(
        request=NaturalLanguageRequest(message='推荐手机')))
    assert result.error_code == 'QUERY_PARSE_FAILED'


def test_missing_or_extra_agent_arguments():
    assert asyncio.run(UserQueryAgent().run()).error_code == 'QUERY_PARSE_FAILED'
    result = asyncio.run(UserQueryAgent().run(request={'message': '推荐手机'}, user_id='not-used'))
    assert result.error_code == 'QUERY_PARSE_FAILED'


def test_result_format_and_safe_error_sentinel(capsys):
    sentinel = 'SENSITIVE_TEST_SENTINEL'
    result = asyncio.run(UserQueryAgent().run(request={'message': 123, 'secret': sentinel}))
    assert sentinel not in result.model_dump_json()
    captured = capsys.readouterr()
    assert sentinel not in captured.out + captured.err
    success = run('推荐手机')
    payload = json.loads(success.model_dump_json())
    assert set(payload['data']) == {'intent'}
    assert payload['data']['intent']['source'] == 'RULE'


def test_cancellation_is_not_swallowed():
    class CancelParser:
        def parse(self, message):
            raise asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(UserQueryAgent(parser=CancelParser()).run(request={'message': '推荐手机'}))


def test_module_has_no_regex_alias_storage_or_llm_dependencies():
    tree = ast.parse(Path('agents/user_query_agent.py').read_text(encoding='utf-8'))
    modules = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert modules == {'__future__', 'pydantic', 'models.query_intent_schema',
                       'models.schemas', 'services.query_parser', 'base_agent', 'traceback'}
    assert not any(isinstance(n, ast.Import) for n in ast.walk(tree))


def test_parse_method_mocked_failure_has_safe_diagnostics(monkeypatch, capsys):
    from unittest.mock import Mock
    mock = Mock(side_effect=RuntimeError('SENSITIVE_EXCEPTION_SENTINEL'))
    monkeypatch.setattr(QueryParser, 'parse', mock)
    result = run('推荐手机')
    assert result.error_code == 'QUERY_PARSE_FAILED' and not result.success
    mock.assert_called_once()
    assert 'SENSITIVE_EXCEPTION_SENTINEL' not in result.model_dump_json()
    captured = capsys.readouterr()
    assert 'SENSITIVE_EXCEPTION_SENTINEL' not in captured.out + captured.err
    assert 'frames' in captured.out + captured.err


def test_agent_does_not_override_public_lifecycle():
    assert UserQueryAgent.run is BaseAgent.run
    assert UserQueryAgent._retry_execute is BaseAgent._retry_execute
