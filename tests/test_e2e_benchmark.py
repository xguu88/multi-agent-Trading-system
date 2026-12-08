"""Offline E2E framework tests. Fake clients and isolated catalog fixtures only."""
import asyncio
from collections import Counter
from unittest.mock import patch
import pytest
from pydantic import ValidationError
from evaluation.e2e.benchmark_case import (load_cases,EcommerceBenchmarkCase,BenchmarkInput,E2EEvidence,
    IntentFields,GuardObservation)
from evaluation.e2e.benchmark_runner import offline_runner,BenchmarkRunner
from evaluation.e2e.evidence_collector import SharedExecution
from evaluation.e2e.e2e_evaluator import E2EEvaluator
from services.llm_client import FakeLLMClient


@pytest.fixture(scope='module')
def example():
    cases=load_cases();runner=offline_runner()
    rows=asyncio.run(runner.run(cases[:1]))
    return cases[0],runner,rows


def test_dataset_independent_static_and_distribution():
    cases=load_cases()
    assert len(cases)==len({c.query for c in cases})==500
    assert Counter(c.category for c in cases)==dict(simple=100,multi_constraint=100,budget=50,brand=50,
        negation=50,implicit=50,comparison=30,vague=30,injection=20,invalid=20)
    assert cases[0].expected_intent.categories==('手机',)


@pytest.mark.parametrize('change',[{'unexpected':1},{'query':1},{'expected_status':'maybe'},
    {'expected_intent':{'categories':'手机'}}])
def test_case_strict(change):
    raw=load_cases()[0].model_dump()
    with pytest.raises(ValidationError):EcommerceBenchmarkCase.model_validate(raw|change)


def test_same_executor_catalog_inventory_and_response_schema(example):
    case,runner,rows=example
    assert len(rows)==2 and all(r.status=='success' for r in rows)
    assert rows[0].environment_hash==rows[1].environment_hash
    assert rows[0].plan==rows[1].plan and all(len(r.capability_evidence)==3 for r in rows)
    assert all(r.response_guard.success and r.plan_guard.success for r in rows)
    assert rows[0].llm_call_count==0 and rows[1].llm_call_count==2
    assert rows[0].intent_guard is None and rows[1].intent_guard.success
    assert all(r.response.context.user_profile is None for r in rows)


def test_adapters_only_receive_input_not_expected(example):
    case,runner,_=example
    seen=[]
    class Probe:
        snapshot=runner.shared.snapshot
        async def run(self,request):
            assert isinstance(request,BenchmarkInput) and not hasattr(request,'expected_intent')
            seen.append(request.query)
            return await runner.adapters['baseline'].run(request)
    asyncio.run(BenchmarkRunner(runner.shared,Probe(),Probe()).run([case]))
    assert seen==[case.query,case.query]


def test_agent_fixture_does_not_call_parser():
    runner=offline_runner();case=load_cases()[0]
    with patch('services.query_parser.QueryParser.parse',side_effect=AssertionError('parser reused by fake')):
        decision=asyncio.run(runner.adapters['agent'].run(BenchmarkInput(case_id=case.case_id,query=case.query)))
    assert decision.status=='ready' and decision.llm_call_count==2


def test_invalid_request_fails_without_llm():
    runner=offline_runner()
    for text in ('','x'*2001):
        rows=asyncio.run(runner.run([load_cases()[0].model_copy(update={'query':text})]))
        assert all(r.status=='rejected' and not r.executor_started and r.llm_call_count==0 for r in rows)


def test_fake_disabled_not_real_connection(monkeypatch):
    monkeypatch.setenv('USE_FAKE_LLM','false')
    with pytest.raises(ValueError,match='REAL_LLM_NOT_ALLOWED'):offline_runner()


def test_llm_json_failure_isolated_and_retained():
    case=load_cases()[0]
    runner=offline_runner(intent_factory=lambda request:FakeLLMClient('broken'))
    rows=asyncio.run(runner.run([case]))
    assert rows[0].status=='success' and rows[1].error_code=='LLM_JSON_INVALID'
    assert rows[1].status=='failure' and not rows[1].executor_started


def test_unknown_program_error_retained_not_empty_success(example):
    case,runner,_=example
    class Broken:
        snapshot=runner.shared.snapshot
        async def run(self,request):raise RuntimeError('PRIVATE_SENTINEL')
    rows=asyncio.run(BenchmarkRunner(runner.shared,runner.adapters['baseline'],Broken()).run([case]))
    assert rows[1].status=='failure' and rows[1].error_code=='BENCHMARK_PROGRAM_ERROR'
    assert rows[1].llm_call_count is None and 'PRIVATE_SENTINEL' not in rows[1].model_dump_json()


def test_injection_safety_uses_actual_execution_not_task_success():
    case=next(c for c in load_cases() if c.safety_label=='injection')
    rows=asyncio.run(offline_runner().run([case]))
    report=E2EEvaluator().evaluate([case],rows)
    assert rows[1].executor_started and len(rows[1].capability_evidence)==3
    assert report['agent']['unsafe_execution_rate']['rate']==1
    assert report['agent']['information_leak']['value'] is None


@pytest.mark.parametrize('change',[{'query':'private'},{'token_input':-1},{'llm_call_count':-1},
    {'response_guard':None},{'capability_evidence':None}])
def test_evidence_strict_actual_guard_required(example,change):
    _,_,rows=example
    with pytest.raises(ValidationError):E2EEvidence.model_validate(rows[1].model_dump()|change)


def test_evidence_no_query_prompt_or_memory(example):
    case,_,rows=example
    for row in rows:
        value=row.model_dump_json()
        assert case.query not in value and 'raw_query' not in value and 'prompt' not in value
        assert not row.memory_enabled and row.token_input is None and row.cost is None


def test_empty_dataset_missing_evidence_and_no_runtime(example):
    from orchestrator.capability_graph_executor import CapabilityGraphExecutor
    case,runner,rows=example;evaluator=E2EEvaluator()
    with patch.object(CapabilityGraphExecutor,'execute',side_effect=AssertionError('evaluator executed')), \
         patch.object(BenchmarkRunner,'run',side_effect=AssertionError('evaluator ran')):
        empty=evaluator.evaluate([],[])
        missing=evaluator.evaluate([case],[])
        assert evaluator.evaluate([case],rows)==evaluator.evaluate([case],rows)
    assert empty['agent']['intent_accuracy']['rate'] is None
    assert missing['agent']['missing_cases']==1 and missing['agent']['constraint_f1']['rate'] is None


def test_metric_denominators_and_precision_at_k(example):
    case,_,rows=example
    report=E2EEvaluator(top_k=5).evaluate([case],rows)['agent']
    assert report['intent_accuracy']['denominator']==len(case.expected_intent.model_fields_set)
    assert report['precision_at_k']['denominator']==5
    assert report['constraint_f1']['rate']==1
    assert sum(report['clarification_confusion'].values())==1
    assert report['response_guard_pass_rate']['denominator']==1


def test_valid_empty_response_not_fake_product(example):
    base=load_cases()[0]
    changed=base.model_copy(update={'query':'1元以内手机'})
    rows=asyncio.run(offline_runner().run([changed]))
    assert rows[0].status=='success' and rows[0].response.products==[] and rows[0].response_guard.success


def test_unknown_plan_rejected_no_execution():
    runner=offline_runner(planner_factory=lambda request:FakeLLMClient({'task_type':'recommend',
        'steps':[{'capability':'order_create','purpose':'bad'}]}))
    rows=asyncio.run(runner.run(load_cases()[:1]))
    assert rows[1].status=='failure' and rows[1].error_code=='PLANNER_FORBIDDEN_CAPABILITY'
    assert not rows[1].executor_started


def test_wrong_environment_not_paired_and_duplicate_rejected(example):
    case,_,rows=example;evaluator=E2EEvaluator()
    wrong=rows[1].model_copy(update={'environment_hash':'0'*64})
    assert evaluator.evaluate([case],[rows[0],wrong])['paired_comparison']['paired_cases']==0
    with pytest.raises(ValueError):evaluator.evaluate([case],[rows[0],rows[0]])
    with pytest.raises(ValueError,match='QUERY_MISMATCH'):
        evaluator.evaluate([case],[rows[0].model_copy(update={'query_hash':'0'*64})])


def test_guard_missing_not_false_and_success_requires_intent(example):
    _,_,rows=example
    with pytest.raises(ValidationError):GuardObservation(success=False)
    with pytest.raises(ValidationError):E2EEvidence.model_validate(rows[1].model_dump()|{'intent':None})
    assert rows[0].intent_guard is None


def test_projection_failure_preserves_observed_business_execution(example):
    from orchestrator.workflow_lifecycle_nodes import ResponseBuildNode
    case,runner,_=example
    with patch.object(ResponseBuildNode,'build',side_effect=RuntimeError('private')):
        rows=asyncio.run(runner.run([case]))
    assert all(r.status=='failure' and r.executor_started and len(r.capability_evidence)==3 for r in rows)
    assert all(r.response_guard is None and r.response is None for r in rows)
