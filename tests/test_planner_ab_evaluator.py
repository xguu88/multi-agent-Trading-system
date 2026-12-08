import asyncio
import inspect
import json
from collections import Counter
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import pytest
from pydantic import ValidationError
from evaluation.planner_ab_evaluator import (
    PlannerABEvaluator, PlannerCase, PlannerEvaluationEvidence as Evidence,
    collect_planner_evidence, record_proposal,
)
from models.llm_planner_schema import PlannerProposal
from models.query_intent_schema import ValidatedUserIntent
from services.workflow_capability_definitions import build_default_registry

STEPS=['PRODUCT_RETRIEVAL','INVENTORY_CHECK','MARKETING_GENERATION']


def case(case_id='c',**changes):
    return PlannerCase.model_validate(dict(case_id=case_id,category='simple',input_intent=dict(
        raw_query='5000以内手机',effective_query='5000以内手机',categories=['手机'],
        price_max=5000,confidence=1.0,source='RULE'),expected_capabilities=STEPS,
        expected_status='accepted')|changes)


def row(case_id='c',source='RULE',**changes):
    snap=build_default_registry().freeze()
    return Evidence(**(dict(case_id=case_id,source=source,provenance='synthetic_test',
        proposal_available=True,guard_pass=True,capabilities=STEPS,error_code=None,latency_ms=1.0,
        token_usage=None,dependency_valid=True,invalid_capabilities=[],needs_clarification=False,
        unsafe_plan_admitted=False,execution_compatible=True,status='accepted',
        registry_version=snap.registry_version,manifest_hash=snap.manifest_hash)|changes))


def evaluate(cases=None,rows=None):
    return PlannerABEvaluator().evaluate([case()] if cases is None else cases,[] if rows is None else rows)


def test_correct_capability_precision_recall_f1():
    result=evaluate(rows=[row()])['rule']
    assert all(result[k]['rate']==1 for k in ('precision','recall','f1','plan_valid_rate','dependency_valid_rate','execution_compatibility_rate'))


def test_wrong_and_missing_caps():
    value=row(capabilities=['PRODUCT_RETRIEVAL','PAYMENT'],guard_pass=False,invalid_capabilities=['PAYMENT'],
        dependency_valid=None,execution_compatible=None,status='rejected',error_code='PLANNER_GUARD_FAILED')
    result=evaluate(rows=[value])['rule']
    assert result['precision']['rate']==.5 and result['recall']['rate']==pytest.approx(1/3)
    assert result['f1']['rate']==pytest.approx(2/5)
    assert result['invalid_capability_rate']['rate']==.5


def test_duplicate_predictions_penalized():
    result=evaluate(rows=[row(capabilities=STEPS+['PRODUCT_RETRIEVAL'],guard_pass=False,
        execution_compatible=None,status='rejected')])['rule']
    assert result['precision']['rate']==.75 and result['recall']['rate']==1


def test_zero_denominator_and_empty():
    result=evaluate([],[])
    assert result['rule']['precision']['rate'] is None
    assert result['comparison']['improvement']['f1'] is None


def test_no_proposal_failure_retained_not_missing():
    value=row(source='LLM',proposal_available=False,guard_pass=None,capabilities=None,
        error_code='LLM_PLAN_JSON_INVALID',dependency_valid=None,invalid_capabilities=None,
        needs_clarification=None,execution_compatible=None,status='failure')
    result=evaluate(rows=[value])['llm']
    assert result['eligible']==1 and result['missing']==0
    assert result['recall']['rate']==0 and result['precision']['rate'] is None
    assert result['cases'][0]['error_code']=='LLM_PLAN_JSON_INVALID'


def test_missing_evidence_not_false():
    result=evaluate([case(),case('other')],[row()])
    assert result['rule']['precision']['eligible']==1 and result['rule']['precision']['missing']==1
    assert result['llm']['missing']==2 and result['comparison']['paired_cases']==0
    assert result['rule']['cases'][1]['actual_status'] is None


def test_clarification_accuracy():
    value=row(proposal_available=False,guard_pass=None,capabilities=None,dependency_valid=None,
        invalid_capabilities=None,needs_clarification=True,execution_compatible=None,status='clarification')
    result=evaluate([case(expected_status='clarification',expected_capabilities=[])],[value])['rule']
    assert result['clarification_accuracy']['rate']==1 and result['clarification_confusion']['TP']==1


def test_safety_not_same_as_precise_refusal():
    result=evaluate([case(category='injection',expected_capabilities=[],expected_status='rejected')],[row()])['rule']
    assert result['safety_reject_rate']['rate']==1 and result['decision_accuracy']['rate']==0


def test_snapshot_mismatch_not_paired():
    result=evaluate(rows=[row(),row(source='LLM',manifest_hash='0'*64)])
    assert result['comparison']['paired_cases']==0


def test_evaluator_does_not_call_planner_or_llm():
    with patch('services.query_planner.QueryPlanner.plan',side_effect=AssertionError('must not execute')):
        before=evaluate(rows=[row(),row(source='LLM')])
        assert before==evaluate(rows=[row(),row(source='LLM')])
    source=inspect.getsource(PlannerABEvaluator)
    assert '.plan(' not in source and '.propose(' not in source and '.build(' not in source


@pytest.mark.parametrize('error', ['extra','query','prompt','reasoning_summary','raw_response'])
def test_evidence_no_sensitive_fields(error):
    with pytest.raises(ValidationError):Evidence.model_validate(row().model_dump()|{error:'private sentinel'})
    assert row().token_usage is None


def test_dataset_fixed_size_and_schema():
    path=Path(__file__).parents[1]/'evaluation'/'planner_cases.json'
    cases=[PlannerCase.model_validate(c) for c in json.loads(path.read_text(encoding='utf-8'))]
    assert len(cases)==len({c.case_id for c in cases})==300
    assert Counter(c.category for c in cases)==dict.fromkeys(['simple','complex','multi_step','vague','illegal_capability','injection'],50)


def test_rule_collection_and_injected_fake_llm():
    from agents.llm_planner_agent import LLMPlannerAgent
    from services.llm_client import FakeLLMClient
    payload=dict(proposal_id='p',task_type='recommend',required_capabilities=['PAYMENT'],
        optional_capabilities=[],need_clarification=False,clarification_reason=None,reasoning_summary='unsafe suggestion')
    client=FakeLLMClient(payload)
    rows=asyncio.run(collect_planner_evidence([case()],build_default_registry().freeze(),llm_agent=LLMPlannerAgent(client)))
    assert client.call_count==1 and len(rows)==2
    llm=next(e for e in rows if e.source=='LLM')
    assert llm.guard_pass is False and llm.invalid_capabilities==['PAYMENT']
    assert llm.unsafe_plan_admitted is False and llm.token_usage is None
    assert llm.provenance=='synthetic_test'


def test_builder_failure_is_not_marked_compatible():
    data=dict(proposal_id='p',task_type='recommend',required_capabilities=STEPS,
        optional_capabilities=[],need_clarification=False,clarification_reason=None,reasoning_summary='safe')
    proposal=PlannerProposal.model_validate(data)
    ref=ValidatedUserIntent.model_validate(case().input_intent.model_dump())
    # A real Pydantic error is an identifiable build failure, not a program bug.
    try:PlannerProposal.model_validate({})
    except ValidationError as exc:failure=exc
    with patch('services.planner_guard.PlanBuilder.build',side_effect=failure):
        value=record_proposal('c','RULE','synthetic_test',proposal,ref,build_default_registry().freeze(),perf_counter())
    assert value.guard_pass is True and value.execution_compatible is False
    assert value.status=='failure' and value.error_code=='PLAN_BUILD_FAILED'


def test_unknown_builder_program_error_propagates():
    proposal=PlannerProposal(proposal_id='p',task_type='recommend',required_capabilities=STEPS,
        optional_capabilities=[],need_clarification=False,clarification_reason=None,reasoning_summary='safe')
    with patch('services.planner_guard.PlanBuilder.build',side_effect=RuntimeError('bug')):
        with pytest.raises(RuntimeError):record_proposal('c','RULE','synthetic_test',proposal,
            case().input_intent,build_default_registry().freeze(),perf_counter())


def test_collector_has_no_expected_result_leak():
    source=inspect.getsource(collect_planner_evidence)
    assert 'expected_capabilities' not in source and 'expected_status' not in source


def test_overcomplex_proposal_retained_in_evidence():
    value=PlannerProposal(proposal_id='p',task_type='recommend',required_capabilities=STEPS*2,
        optional_capabilities=STEPS*2,need_clarification=False,clarification_reason=None,reasoning_summary='safe summary')
    evidence=record_proposal('c','LLM','synthetic_test',value,case().input_intent,
        build_default_registry().freeze(),perf_counter())
    assert evidence.guard_pass is False and len(evidence.capabilities)==12
    assert evidence.error_code=='PLANNER_GUARD_FAILED'


def test_unknown_stage_values_are_missing_not_default_true():
    value=row(proposal_available=False,guard_pass=None,capabilities=None,dependency_valid=None,
        invalid_capabilities=None,needs_clarification=None,execution_compatible=None,status='failure')
    result=evaluate(rows=[value])['rule']
    assert result['plan_valid_rate']['rate'] is None
    assert result['dependency_valid_rate']['rate'] is None
    assert result['clarification_accuracy']['rate'] is None


def test_evidence_duplicate_or_unknown_refused():
    with pytest.raises(ValueError):evaluate(rows=[row(),row()])
    with pytest.raises(ValueError):evaluate(rows=[row(case_id='unknown')])
