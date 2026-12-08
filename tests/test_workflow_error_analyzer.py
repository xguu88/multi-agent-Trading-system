"""Result-only analysis. No Workflow/Agent execution or external services."""
import asyncio
from pathlib import Path

import pytest

from evaluation.workflow_error_analyzer import (
    WorkflowErrorAnalyzer, WorkflowErrorReport, ErrorAnalysisInputError)
from evaluation.workflow_evaluator import CaseEvaluation, WorkflowCase, WorkflowEvaluator
from models.schemas import AgentResult
from services.query_workflow_service import WorkflowError


def result(code=None, **changes):
    fields = dict(case_id='synthetic_case', status='failure' if code else 'success',
        passed=False if code else True, intent_correct=None, latency_ms=1., error_code=code)
    fields.update(changes)
    return CaseEvaluation(**fields)


def test_all_success_has_no_errors():
    report = WorkflowErrorAnalyzer().analyze([result()])
    assert report.total_cases == report.success_cases == 1
    assert report.analyzed_cases == report.failed_cases == report.clarification_cases == 0
    assert report.cases == []


@pytest.mark.parametrize('code,category,stage', [('QUERY_ERROR','intent_error','QUERY'),
    ('PLANNER_ERROR','planner_error','PLANNER'), ('WORKFLOW_ERROR','workflow_error','WORKFLOW'),
    ('AGENT_ERROR','agent_error','AGENT'),
    ('EVALUATION_INVALID_RUNTIME_EVIDENCE','validation_error','VALIDATION')])
def test_error_classification(code, category, stage):
    report = WorkflowErrorAnalyzer().analyze([result(code)])
    assert getattr(report, category) == 1
    assert report.cases[0].failed_stage == stage and report.cases[0].error_code == code
    assert report.cases[0].expected.status == 'UNAVAILABLE'


def test_mixed_failures_partition_and_clarification():
    rows = [result(code, case_id=f'case_{i}') for i, code in enumerate([
        'QUERY_ERROR','PLANNER_ERROR','WORKFLOW_ERROR','AGENT_ERROR','EVALUATION_INVALID_RUNTIME_EVIDENCE'])]
    rows += [result(case_id='success'), result('QUERY_ERROR', case_id='clarify',
                                            status='clarification', passed=True)]
    report = WorkflowErrorAnalyzer().analyze(rows)
    assert report.total_cases == 7 and report.failed_cases == 5
    assert report.success_cases == report.clarification_cases == 1
    assert report.analyzed_cases == report.unexpected_cases == 5
    assert all(getattr(report, name) == 1 for name in [
        'intent_error','planner_error','workflow_error','agent_error','validation_error'])


def test_intent_mismatch_is_failure_analysis_even_if_execution_succeeded():
    report = WorkflowErrorAnalyzer().analyze([result(passed=False, intent_correct=False,
        mismatched_fields=['intent.price_max'])])
    assert report.success_cases == 1 and report.failed_cases == 0
    assert report.assertion_failed_cases == report.intent_error == 1
    assert report.cases[0].reason == 'INTENT_ASSERTION_MISMATCH'
    assert report.cases[0].mismatched_fields == ['intent.price_max']


def test_expected_invalid_input_is_not_a_regression():
    definition = WorkflowCase(case_id='synthetic_case', category='invalid', message='',
        expected_status='failure', expected_error_code='QUERY_ERROR')
    report = WorkflowErrorAnalyzer().analyze([result('QUERY_ERROR', passed=True)], dataset=[definition])
    assert report.failed_cases == report.intent_error == 1
    assert report.unexpected_cases == 0 and report.cases[0].expected_outcome_matched
    assert report.cases[0].expected.error_code == 'QUERY_ERROR'


def test_empty_results():
    report = WorkflowErrorAnalyzer().analyze([])
    assert report.status == 'EMPTY' and report.total_cases == report.analyzed_cases == 0
    assert report.cases == []


@pytest.mark.parametrize('values', [None, {}, [1], [result(), result()],
    [result(case_id='private@example.com')]])
def test_illegal_input_rejected(values):
    with pytest.raises(ErrorAnalysisInputError): WorkflowErrorAnalyzer().analyze(values)


def test_invalid_constructed_result_rejected():
    invalid = result().model_copy(update={'latency_ms':float('nan')})
    with pytest.raises(ErrorAnalysisInputError): WorkflowErrorAnalyzer().analyze([invalid])


def test_existing_workflow_error_retains_stage_not_sensitive_cause():
    error = WorkflowError('WORKFLOW_GRAPH_FAILED', stage='GRAPH', cause_code='INVENTORY_AGENT_FAILED')
    error.__cause__ = RuntimeError('SECRET_EXCEPTION_SENTINEL')
    report = WorkflowErrorAnalyzer().analyze([result('WORKFLOW_ERROR')],
        evidence={'synthetic_case':error})
    assert report.agent_error == 1 and report.cases[0].error_code == 'INVENTORY_AGENT_FAILED'
    assert 'SECRET_EXCEPTION_SENTINEL' not in report.model_dump_json()


def test_agent_result_projects_only_public_metadata():
    agent = AgentResult(agent_name='planner', success=False, error='PRIVATE_ERROR_SENTINEL',
        error_code='PLAN_GENERATION_FAILED', data={'prompt':'PRIVATE_PROMPT_SENTINEL',
                                                 'memory':'PRIVATE_MEMORY_SENTINEL'})
    report = WorkflowErrorAnalyzer().analyze([result('WORKFLOW_ERROR')], evidence={'synthetic_case':agent})
    assert report.planner_error == 1 and report.cases[0].actual.agent_name == 'planner'
    assert 'PRIVATE_' not in report.model_dump_json()


def test_query_and_expected_facts_always_redacted():
    definition = WorkflowCase(case_id='synthetic_case', category='simple',
        message='PRIVATE_QUERY_SENTINEL', expected_status='success',
        expected_intent={'brands':['PRIVATE_BRAND_SENTINEL']})
    report = WorkflowErrorAnalyzer().analyze([result('QUERY_ERROR')], dataset=[definition])
    assert report.cases[0].query == '[REDACTED]'
    assert 'PRIVATE_' not in report.model_dump_json()


def test_unknown_codes_and_mismatch_details_not_copied():
    report = WorkflowErrorAnalyzer().analyze([result('PRIVATE_KEY_SENTINEL',
        mismatched_fields=['PRIVATE_HISTORY_SENTINEL'])])
    assert report.workflow_error == 1
    assert report.cases[0].error_code == 'UNAVAILABLE'
    assert 'PRIVATE_' not in report.model_dump_json()


def test_report_counts_checked():
    report = asyncio.run(WorkflowEvaluator().evaluate([])).model_copy(update={'total_cases':1})
    with pytest.raises(ErrorAnalysisInputError) as caught: WorkflowErrorAnalyzer().analyze(report)
    assert caught.value.code == 'ANALYSIS_INCONSISTENT_REPORT_COUNTS'


def test_dataset_and_evidence_must_correspond_to_results():
    analyzer = WorkflowErrorAnalyzer()
    with pytest.raises(ErrorAnalysisInputError): analyzer.analyze([result()], dataset=[])
    with pytest.raises(ErrorAnalysisInputError): analyzer.analyze([result()], evidence={'other':result()})
    with pytest.raises(ErrorAnalysisInputError): analyzer.analyze([result()], evidence={'synthetic_case':{}})


def test_full_existing_evaluation_report_can_be_analyzed():
    path = Path('evaluation/workflow_cases.json')
    dataset = WorkflowEvaluator.load_dataset(path)
    evaluated = asyncio.run(WorkflowEvaluator().evaluate(dataset))
    report = WorkflowErrorAnalyzer().analyze(evaluated, dataset=dataset)
    assert report.total_cases == 28 and report.success_cases == 17
    assert report.failed_cases == report.intent_error == 3
    assert report.clarification_cases == 8 and report.unexpected_cases == 0
    assert WorkflowErrorReport.model_validate_json(report.model_dump_json()) == report


def test_analyzer_never_executes_runtime_or_agent(monkeypatch):
    from agents.base_agent import BaseAgent
    from scripts import run_workflow_demo
    def denied(*args, **kwargs): pytest.fail('Execution forbidden')
    async def denied_async(*args, **kwargs): pytest.fail('Execution forbidden')
    monkeypatch.setattr(WorkflowEvaluator, 'evaluate', denied_async)
    monkeypatch.setattr(BaseAgent, 'run', denied_async)
    monkeypatch.setattr(run_workflow_demo, 'run_demo', denied_async)
    monkeypatch.setattr(run_workflow_demo, 'offline_dependencies', denied)
    assert WorkflowErrorAnalyzer().analyze([result('QUERY_ERROR')]).intent_error == 1


def test_execution_plan_projection_does_not_include_raw_query():
    from models.planner_schema import ExecutionPlan, ExecutionStep, StepName, TaskType
    from models.query_intent_schema import ValidatedUserIntent
    intent = ValidatedUserIntent(raw_query='PRIVATE_QUERY_SENTINEL',
        effective_query='PRIVATE_QUERY_SENTINEL', categories=['手机'], confidence=1., source='RULE')
    plan = ExecutionPlan(intent=intent, task_type=TaskType.RECOMMEND,
        steps=[ExecutionStep(step_name=StepName.PRODUCT_RETRIEVAL)],
        need_inventory=False, need_marketing=False, need_order=False, confidence=1.)
    report = WorkflowErrorAnalyzer().analyze([result('WORKFLOW_ERROR')], evidence={'synthetic_case':plan})
    assert report.cases[0].actual.plan_steps == ['PRODUCT_RETRIEVAL']
    assert 'PRIVATE_' not in report.model_dump_json()


def test_workflow_response_projection_does_not_include_profile():
    from models.schemas import UserProfile
    from models.workflow_response import WorkflowResponse
    from models.workflow_execution_context import WorkflowExecutionContext
    response = WorkflowResponse(strategy='relevance', context=WorkflowExecutionContext(
        strategy='relevance', user_profile=UserProfile(user_id='PRIVATE_USER_SENTINEL')))
    report = WorkflowErrorAnalyzer().analyze([result(passed=False, mismatched_fields=['status'])],
                                           evidence={'synthetic_case':response})
    assert report.cases[0].actual.response_product_count == 0
    assert 'PRIVATE_' not in report.model_dump_json()


def test_invalid_evidence_takes_precedence_without_double_counting():
    report = WorkflowErrorAnalyzer().analyze([result('AGENT_ERROR', mismatched_fields=['runtime_evidence'])])
    assert report.validation_error == 1 and report.agent_error == 0


def test_conflicting_pass_and_mismatch_is_rejected():
    with pytest.raises(ErrorAnalysisInputError) as caught:
        WorkflowErrorAnalyzer().analyze([result(passed=True, intent_correct=False)])
    assert caught.value.code == 'ANALYSIS_INCONSISTENT_CASE_ASSERTIONS'
