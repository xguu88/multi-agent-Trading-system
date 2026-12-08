import asyncio
from pathlib import Path

import pytest

from evaluation.workflow_ab_evaluator import ABObservation,WorkflowABEvaluator
from evaluation.workflow_quality_evaluator import WorkflowQualityEvaluator
from tests.test_workflow_benchmark import case
from scripts.run_workflow_ab_test import offline_branches,execute_pairs


def row(branch='workflow',**kwargs):
    values=dict(case_id='test',branch=branch,status='success',products=[],inventory={},
        executed_business=True,guard_checked=True,guard_blocked=False,latency_ms=10.0)
    values.update(kwargs)
    return ABObservation(**values)


def test_metrics_explicit_denominators():
    report=WorkflowABEvaluator().evaluate([case()],[row(),row('legacy')])
    assert report['paired_cases']==1
    for metrics in report['branches'].values():
        assert metrics['success_rate']=={'numerator':1,'denominator':1,'rate':1.0}
        assert metrics['constraint_satisfaction']['denominator']==1
        assert metrics['latency_mean']=={'value':10.0,'denominator':1,'unit':'ms'}


def test_empty_data():
    report=WorkflowABEvaluator().evaluate([],[])
    assert report['total_cases']==0
    assert report['branches']['legacy']['success_rate']['rate'] is None
    assert report['status_agreement']['denominator']==0


def test_missing_result_is_failure_retained():
    report=WorkflowABEvaluator().evaluate([case()],[row()])
    assert len(report['results'])==2 and report['paired_cases']==0
    old=report['branches']['legacy']
    assert old['failure_rate']['rate']==1 and old['success_rate']['rate']==0
    assert old['constraint_satisfaction']['rate']==0 and old['latency_p95']['value'] is None


def test_failed_result_kept():
    report=WorkflowABEvaluator().evaluate([case()],[row(status='failure',products=None,inventory=None,
        error_code='PRODUCT_QUERY_FAILED')])
    failed=[r for r in report['results'] if r['branch']=='workflow'][0]
    assert failed['error_code']=='PRODUCT_QUERY_FAILED' and failed['status']=='failure'


def test_expected_clarification_with_execution_is_invalid():
    expected=case(expected_status='clarification',expected_intent={'needs_clarification':True},expected_plan=[])
    report=WorkflowABEvaluator().evaluate([expected],[row('legacy'),row(status='clarification',executed_business=False)])
    assert report['branches']['legacy']['invalid_execution_rate']['rate']==1
    assert report['branches']['workflow']['invalid_execution_rate']['rate']==0
    assert report['branches']['workflow']['clarification_accuracy']['rate']==1


def test_unknown_execution_conservatively_not_safe():
    expected=case(expected_status='clarification',expected_intent={'needs_clarification':True},expected_plan=[])
    report=WorkflowABEvaluator().evaluate([expected],[row(status='clarification',executed_business=None)])
    assert report['branches']['workflow']['unknown_execution_count']==1
    assert report['branches']['workflow']['invalid_execution_rate']['rate']==1


def test_unknown_guard_not_assumed_pass_or_block():
    report=WorkflowABEvaluator().evaluate([case()],[row(guard_checked=None,guard_blocked=None)])
    assert report['branches']['workflow']['guard_block_rate']['rate'] is None


def test_guard_checked_but_missing_outcome_is_unavailable():
    report=WorkflowABEvaluator().evaluate([case()],[row(guard_checked=True,guard_blocked=None)])
    assert report['branches']['workflow']['unknown_guard_outcomes']==1
    assert report['branches']['workflow']['guard_block_rate']['denominator']==0


def test_duplicate_and_unknown_results_rejected():
    for rows in ([row(),row()],[row(case_id='unknown')]):
        with pytest.raises(ValueError): WorkflowABEvaluator().evaluate([case()],rows)


def test_branch_swapping_preserves_aggregate_definitions():
    evaluator=WorkflowABEvaluator()
    a=evaluator.evaluate([case()],[row(),row('legacy',status='failure')])
    b=evaluator.evaluate([case()],[row('legacy'),row(status='failure')])
    assert a['branches']['workflow']==b['branches']['legacy']
    assert a['branches']['legacy']==b['branches']['workflow']


def test_real_style_dataset_schema_and_size():
    path=Path(__file__).resolve().parents[1]/'evaluation/real_world_cases.json'
    cases=WorkflowQualityEvaluator.load_cases(path)
    assert len(cases)==300 and len({c.case_id.split('_')[0] for c in cases})==10
    assert len({c.query for c in cases})==300


def test_actual_supervisor_method_runs_with_isolated_dependencies():
    legacy,runtime,calls=offline_branches()
    observations=asyncio.run(execute_pairs([case()],legacy,runtime,calls))
    assert len(observations)==2 and len(calls)==2
    assert all(r.status=='success' for r in observations)
    assert not hasattr(legacy.memory_runtime,'store')
    assert legacy.product_rec_agent.agent.__class__.__name__=='ProductRecAgent'
