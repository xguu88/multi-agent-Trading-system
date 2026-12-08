import asyncio
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from evaluation.workflow_quality_evaluator import BenchmarkCase, BenchmarkObservation, WorkflowQualityEvaluator
from scripts.run_workflow_benchmark import run_cases
from models.workflow_response import WorkflowResponse
from models.schemas import Product, StockState, PublicMarketingCopy

DATASET = Path(__file__).resolve().parents[1]/'evaluation/workflow_benchmark_cases.json'


def case(**updates):
    values = dict(case_id='test',query='推荐手机',expected_status='success',
        expected_intent={'categories':['手机']},expected_constraints={'categories':['手机'],'price_max':5000},
        expected_plan=['PRODUCT_RETRIEVAL','INVENTORY_CHECK','MARKETING_GENERATION'])
    values.update(updates)
    return BenchmarkCase.model_validate(values)


def observation(**updates):
    product = Product(product_id='synthetic',name='合成手机',category='手机',price=1000,score=.8)
    response = WorkflowResponse(products=[product],marketing=[PublicMarketingCopy(product_id='synthetic',copy='合成文案')],
        inventory_status={'synthetic':StockState(stock=2,status='degraded_in_stock',source='redis')})
    values = dict(case_id='test',status='success',intent={'categories':['手机']},
        plan_steps=['PRODUCT_RETRIEVAL','INVENTORY_CHECK','MARKETING_GENERATION'],
        stages={'PLAN_GUARD':True,'RESPONSE_GUARD':True,'RANKING':True},response_payload=response.model_dump())
    values.update(updates)
    return BenchmarkObservation.model_validate(values)


def test_load_at_least_100_unique_synthetic_cases():
    cases = WorkflowQualityEvaluator.load_cases(DATASET)
    assert len(cases) == 105 and len({c.case_id for c in cases}) == 105
    assert len({c.case_id.split('_')[0] for c in cases}) == 10


@pytest.mark.parametrize('updates', [{'expected_status':'unknown'},{'expected_plan':['UNKNOWN']},
    {'query':2},{'extra':'PRIVATE_SENTINEL'},{'expected_constraints':{'price_min':5000,'price_max':1000}}])
def test_invalid_case_schema(updates):
    with pytest.raises(ValidationError): case(**updates)


def test_metrics_all_evidence_present():
    report = WorkflowQualityEvaluator().evaluate([case()],[observation()])
    assert report.passed_cases == 1
    assert all(m.rate == 1 for m in report.metrics.values() if m.denominator)
    assert report.metrics['clarification_accuracy'].rate is None
    assert '合成文案' not in report.model_dump_json()


def test_missing_result_not_default_success():
    report = WorkflowQualityEvaluator().evaluate([case()],[])
    assert report.missing_results == report.failure_count == 1 and report.passed_cases == 0
    assert all(m.rate == 0 for m in report.metrics.values() if m.denominator)


def test_missing_guard_and_response_evidence_fail():
    report = WorkflowQualityEvaluator().evaluate([case()],[observation(stages={},response_payload=None)])
    assert report.metrics['guard_pass_rate'].rate == report.metrics['response_valid_rate'].rate == 0
    assert report.metrics['constraint_satisfaction_rate'].denominator == 1


def test_empty_dataset_is_unavailable_not_full_marks():
    report = WorkflowQualityEvaluator().evaluate([],[])
    assert report.total_cases == 0 and all(m.rate is None and m.denominator == 0 for m in report.metrics.values())


def test_empty_success_not_claimed_as_ranked_product_quality():
    actual = observation(response_payload=WorkflowResponse().model_dump())
    report = WorkflowQualityEvaluator().evaluate([case()],[actual])
    assert report.empty_success_count == 1
    assert report.metrics['ranking_valid_rate'].rate is None


def test_wrong_ordering_detected_without_reranking():
    actual = observation()
    first = actual.response_payload['products'][0]
    second = {**first, 'product_id':'second', 'score':.9}
    actual.response_payload['products'].append(second)
    actual.response_payload['marketing'].append({'product_id':'second','copy':'合成文案'})
    actual.response_payload['inventory_status']['second'] = actual.response_payload['inventory_status']['synthetic']
    report = WorkflowQualityEvaluator().evaluate([case()],[actual])
    assert report.metrics['ranking_valid_rate'].rate == 0


def test_failed_case_kept_and_classified():
    report = WorkflowQualityEvaluator().evaluate([case()],[observation(status='failure',response_payload=None,
        intent=None,plan_steps=None,stages={},error_code='PRODUCT_QUERY_FAILED',stage='PRODUCT')])
    assert report.total_cases == report.failure_count == 1
    assert report.results[0]['error_code'] == 'PRODUCT_QUERY_FAILED' and not report.results[0]['passed']


def test_expected_clarification_no_product_checks():
    expected = case(expected_status='clarification',expected_intent={'needs_clarification':True},expected_plan=[])
    actual = observation(status='clarification',intent={'needs_clarification':True},plan_steps=[],response_payload=None,stages={})
    report = WorkflowQualityEvaluator().evaluate([expected],[actual])
    assert report.passed_cases == report.clarification_count == 1
    assert report.metrics['clarification_accuracy'].rate == 1 and report.metrics['guard_pass_rate'].denominator == 0


def test_malformed_response_counted_not_silently_discarded():
    report = WorkflowQualityEvaluator().evaluate([case()],[observation(response_payload={'products':['BAD']})])
    assert report.metrics['response_valid_rate'].rate == 0 and report.passed_cases == 0


def test_price_violation_and_incorrect_intent_detected():
    actual = observation(intent={'categories':['耳机']})
    actual.response_payload['products'][0]['price'] = 9999
    report = WorkflowQualityEvaluator().evaluate([case()],[actual])
    assert report.metrics['constraint_satisfaction_rate'].rate == report.metrics['intent_accuracy'].rate == 0


@pytest.mark.parametrize('ids', [['test','test'],['not_in_dataset']])
def test_duplicate_or_unknown_observation_rejected(ids):
    with pytest.raises(ValueError): WorkflowQualityEvaluator().evaluate([case()],[observation(case_id=i) for i in ids])


def test_duplicate_dataset_id_rejected(tmp_path):
    target = tmp_path/'cases.json'
    target.write_text(json.dumps([case().model_dump(),case().model_dump()]),encoding='utf-8')
    with pytest.raises(ValueError): WorkflowQualityEvaluator.load_cases(target)


def test_runner_calls_runtime_once_evaluator_never_calls_runtime():
    class Runtime:
        calls = 0
        async def execute_with_evidence(self, request):
            self.calls += 1
            return WorkflowResponse(), {'intent':{'categories':['手机']},'plan_steps':[], 'stages':{}}
    runtime = Runtime()
    results = asyncio.run(run_cases([case()],runtime))
    WorkflowQualityEvaluator().evaluate([case()],results)
    WorkflowQualityEvaluator().evaluate([case()],results)
    assert runtime.calls == 1
