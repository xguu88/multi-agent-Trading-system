"""Stage 6.2 only executes Stage 6.1 offline Runtime or synthetic test ports."""
import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from evaluation.workflow_evaluator import (
    WorkflowEvaluator, WorkflowCase, EvaluationReport, EvaluationDatasetError)

DATASET = Path(__file__).resolve().parents[1] / 'evaluation/workflow_cases.json'


def case(message='推荐手机', **changes):
    value = dict(case_id='single', category='simple', message=message,
                 expected_status='success', expected_intent={'categories':['手机']})
    value.update(changes)
    return WorkflowCase.model_validate(value)


def test_dataset_reading_and_coverage():
    cases = WorkflowEvaluator.load_dataset(DATASET)
    assert len(cases) == 28 and len({c.case_id for c in cases}) == 28
    assert {c.category for c in cases} == {
        'simple', 'budget', 'brand_exclusion', 'multi_category', 'clarification', 'invalid'}
    assert any(len(c.message) > 2000 for c in cases)


def test_single_real_offline_case():
    output = asyncio.run(WorkflowEvaluator().evaluate_case(case(
        '旅行拍照手机，预算5000以内', category='budget',
        expected_intent={'categories':['手机'],'price_max':5000,'occasion':'旅行'})))
    assert output.status == 'success' and output.passed and output.intent_correct
    assert output.latency_ms >= 0 and not output.mismatched_fields


def test_full_dataset_uses_existing_demo_without_reparsing():
    report = asyncio.run(WorkflowEvaluator().evaluate(DATASET))
    assert isinstance(report, EvaluationReport)
    assert report.total_cases == report.passed_cases == 28
    assert report.failed_assertions == 0 and report.intent_accuracy == 1.0
    assert report.success_count + report.failure_count + report.clarification_count == 28
    assert report.failure_count == 3 and report.clarification_count == 8
    assert report.success_count == 17


def test_metric_denominators_and_exact_interpolated_latency():
    ticks = iter([0., .01, 1., 1.02, 2., 2.03])
    cases = [case(case_id='success'),
        case('手机和耳机各一个，总预算5000', case_id='clarify', category='clarification',
             expected_status='clarification', expected_intent={'needs_clarification':True}),
        case('', case_id='invalid', category='invalid', expected_status='failure',
             expected_intent=None, expected_error_code='QUERY_ERROR')]
    report = asyncio.run(WorkflowEvaluator(clock=lambda:next(ticks)).evaluate(cases))
    assert report.total_cases == 3 and report.success_count == report.failure_count == report.clarification_count == 1
    assert report.intent_evaluated_cases == 2 and report.intent_accuracy == 1
    assert report.workflow_success_rate == pytest.approx(1/3)
    assert report.case_pass_rate == 1 and report.passed_cases == 3
    assert report.latency_mean == pytest.approx(20)
    assert report.latency_p95 == pytest.approx(29)


def test_empty_dataset_is_unavailable_not_perfect():
    report = asyncio.run(WorkflowEvaluator().evaluate([]))
    assert report.status == 'EMPTY' and report.total_cases == 0 and report.results == []
    assert report.intent_accuracy is report.workflow_success_rate is report.case_pass_rate is None
    assert report.latency_mean is report.latency_p95 is None


def test_runtime_failure_explicit_and_not_retried():
    runtime = AsyncMock(return_value={'status':'failure','success':False,
        'error_code':'AGENT_ERROR','trace':{'intent':None},'response':None})
    report = asyncio.run(WorkflowEvaluator(runtime=runtime).evaluate([case()]))
    assert report.failure_count == 1 and report.failed_assertions == 1
    assert report.intent_accuracy == 0 and report.results[0].error_code == 'AGENT_ERROR'
    runtime.assert_awaited_once_with('推荐手机', top_k=3)


def test_unknown_runtime_program_error_propagates():
    runtime = AsyncMock(side_effect=RuntimeError('Synthetic program bug'))
    with pytest.raises(RuntimeError, match='Synthetic program bug'):
        asyncio.run(WorkflowEvaluator(runtime=runtime).evaluate([case()]))
    runtime.assert_awaited_once()


def test_clarification_is_non_success_but_can_pass():
    report = asyncio.run(WorkflowEvaluator().evaluate([case(
        '推荐鞋子', category='clarification', expected_status='clarification',
        expected_intent={'needs_clarification':True,'reason':'unknown_category'})]))
    assert report.clarification_count == 1 and report.workflow_success_rate == 0
    assert report.failure_count == 0 and report.case_pass_rate == 1 and report.intent_accuracy == 1


def test_wrong_budget_expectation_is_detected():
    report = asyncio.run(WorkflowEvaluator().evaluate([case(
        '手机预算5000以内', expected_intent={'categories':['手机'],'price_max':6000})]))
    assert report.success_count == 1 and report.intent_accuracy == 0
    assert report.failed_assertions == 1
    assert report.results[0].mismatched_fields == ['intent.price_max']


@pytest.mark.parametrize('evidence', [{},
    {'status':'success','success':False,'trace':{},'response':{}},
    {'status':'success','success':True,'trace':{'intent':[]},'response':{}},
    {'status':'failure','success':False,'trace':{},'response':None},
    {'status':'success','success':True,'trace':{},'response':{}}])
def test_malformed_runtime_evidence_not_counted_success(evidence):
    report = asyncio.run(WorkflowEvaluator(runtime=AsyncMock(return_value=evidence)).evaluate([case()]))
    assert report.failure_count == 1 and report.failed_assertions == 1
    assert report.results[0].error_code == 'EVALUATION_INVALID_RUNTIME_EVIDENCE'


@pytest.mark.parametrize('values', [{}, [{'case_id':'missing'}],
    [case().model_dump(exclude_unset=True)] * 2])
def test_invalid_dataset_schema_or_duplicate_ids(tmp_path, values):
    path = tmp_path / 'cases.json'
    path.write_text(json.dumps(values), encoding='utf-8')
    with pytest.raises(EvaluationDatasetError): WorkflowEvaluator.load_dataset(path)


def test_invalid_json_has_stable_error(tmp_path):
    path = tmp_path / 'cases.json'
    path.write_text('{bad', encoding='utf-8')
    with pytest.raises(EvaluationDatasetError) as caught:
        WorkflowEvaluator.load_dataset(path)
    assert caught.value.code == 'EVALUATION_INVALID_DATASET_JSON'


def test_report_roundtrip_and_no_queries_retained():
    report = asyncio.run(WorkflowEvaluator().evaluate([case()]))
    assert EvaluationReport.model_validate_json(report.model_dump_json()) == report
    assert '推荐手机' not in report.model_dump_json()
    assert 'raw_query' not in report.model_dump_json()


def test_no_real_services_or_memory_writers(monkeypatch):
    import sqlite3
    import redis
    import redis.asyncio
    from langchain_openai import ChatOpenAI
    from services.memory_store import MemoryStore
    def denied(*args, **kwargs): pytest.fail('Storage or LLM prohibited')
    async def denied_async(*args, **kwargs): pytest.fail('Storage or LLM prohibited')
    with monkeypatch.context() as guard:
        guard.setattr(sqlite3, 'connect', denied)
        guard.setattr(redis.Redis, 'execute_command', denied)
        guard.setattr(redis.asyncio.Redis, 'execute_command', denied_async)
        guard.setattr(ChatOpenAI, 'ainvoke', denied_async)
        guard.setattr(MemoryStore, 'save_session', denied_async)
        assert asyncio.run(WorkflowEvaluator().evaluate([case()])).passed_cases == 1


def test_evaluator_has_no_parser_or_business_imports():
    import ast
    tree = ast.parse(Path('evaluation/workflow_evaluator.py').read_text(encoding='utf-8'))
    forbidden = ('services.query_parser', 'agents', 'redis', 'sqlalchemy',
        'services.memory', 'services.order', 'services.mcp')
    assert not any(isinstance(n, ast.ImportFrom) and n.module and n.module.startswith(forbidden)
                   for n in ast.walk(tree))
