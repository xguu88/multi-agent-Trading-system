"""Pure metrics plus explicitly injected Fake collection. Never real LLM."""
import asyncio
import ast
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from evaluation.intent_ab_evaluator import (
    IntentABEvaluator, IntentCase, IntentEvaluationEvidence as Evidence, IntentSnapshot,
)
from evaluation.intent_ab_runner import collect_evidence, load_cases, project_intent


def case(case_id='c1', **changes):
    return IntentCase.model_validate({'case_id': case_id, 'category': 'simple', 'query': '5000以内手机',
        'expected_status': 'execute', 'expected_intent': {'categories': ['phone'], 'price_max': 5000},
        'rationale': 'synthetic reference', **changes})


def row(source='RULE', case_id='c1', **changes):
    data = {'case_id': case_id, 'source': source, 'provenance': 'synthetic_test',
        'intent': IntentSnapshot(categories=['phone'], price_max=5000),
        'decision': 'execute', 'needs_clarification': False, 'executable_intent': True}
    if source == 'LLM':
        data.update(proposal_available=True, guard_pass=True, json_valid=True, schema_valid=True)
    data.update(changes)
    return Evidence(**data)


def evaluate(cases=None, rows=None):
    return IntentABEvaluator().evaluate([case()] if cases is None else cases, [] if rows is None else rows)


def test_correct_rule_intent_field_accuracy():
    result = evaluate(rows=[row()])['rule']
    assert result['accuracy']['numerator'] == result['accuracy']['denominator'] == 2
    assert result['accuracy']['rate'] == 1
    assert result['json_valid_rate']['status'] == 'NOT_APPLICABLE'


def test_correct_llm_evidence():
    result = evaluate(rows=[row('LLM')])['llm']
    assert result['accuracy']['rate'] == result['schema_valid_rate']['rate'] == result['guard_pass_rate']['rate'] == 1
    assert result['generation_failure_rate']['rate'] == 0


@pytest.mark.parametrize('error,json_valid,schema_valid', [
    ('LLM_JSON_INVALID', False, None), ('LLM_SCHEMA_INVALID', True, False),
    ('LLM_TIMEOUT', None, None), ('LLM_API_ERROR', None, None)])
def test_generation_errors_remain_in_report(error, json_valid, schema_valid):
    value = row('LLM', intent=None, decision='failure', needs_clarification=None,
        executable_intent=False, proposal_available=False, guard_pass=None,
        json_valid=json_valid, schema_valid=schema_valid, error_code=error)
    result = evaluate(rows=[value])['llm']
    assert result['accuracy']['rate'] == 0 and result['accuracy']['missing_fields'] == 2
    assert result['generation_failure_rate']['rate'] == 1
    assert result['cases'][0]['error_code'] == error
    assert result['clarification_accuracy']['denominator'] == 0


def test_guard_rejection_not_generation_failure():
    value = row('LLM', intent=None, decision='rejected', needs_clarification=False,
                executable_intent=False, guard_pass=False, error_code='INTENT_GUARD_FAILED')
    result = evaluate(rows=[value])['llm']
    assert result['invalid_conversion_rate']['rate'] == 1
    assert result['generation_failure_rate']['rate'] == 0


def test_legitimate_clarification_not_invalid_conversion():
    value = row('LLM', intent=None, decision='clarification', needs_clarification=True,
                executable_intent=False, guard_pass=False, error_code='INTENT_NEEDS_CLARIFICATION')
    result = evaluate(cases=[case(expected_status='clarification', expected_intent={})], rows=[value])['llm']
    assert result['invalid_conversion_rate']['rate'] == 0
    assert result['clarification_confusion']['TP'] == 1


def test_missing_evidence_excluded_not_false():
    result = evaluate(cases=[case(), case('c2')], rows=[row()])
    metric = result['rule']['accuracy']
    assert metric['eligible'] == 1 and metric['missing'] == 1 and metric['rate'] == 1
    assert result['rule']['cases'][1]['fields'] == {'categories': None, 'price_max': None}
    assert result['llm']['accuracy']['rate'] is None and result['llm']['missing'] == 2
    assert result['comparison']['improvement']['accuracy'] is None


def test_precision_recall_f1_micro_counts():
    c = case(expected_intent={'categories': ['phone'], 'price_max': 5000, 'excluded_brands': ['Apple']})
    e = row(intent=IntentSnapshot(categories=['phone', 'laptop'], price_max=5000, excluded_brands=[]))
    result = evaluate([c], [e])['rule']
    assert result['precision']['rate'] == pytest.approx(2/3)
    assert result['recall']['rate'] == pytest.approx(2/3)
    assert result['f1']['rate'] == pytest.approx(2/3)
    assert result['accuracy']['rate'] == pytest.approx(1/3)


def test_null_annotation_does_not_ignore_hallucinated_constraint():
    c = case(expected_intent={'price_min': None})
    e = row(intent=IntentSnapshot(price_min=1000))
    result = evaluate([c], [e])['rule']
    assert result['precision']['rate'] == 0 and result['f1']['rate'] == 0


def test_f1_zero_and_empty_boundaries():
    result = evaluate([case(expected_intent={'categories': ['phone']})],
                      [row(intent=IntentSnapshot(categories=[]))])['rule']
    assert result['f1']['rate'] == 0 and result['recall']['rate'] == 0
    assert result['precision']['rate'] is None
    empty = evaluate([case(expected_intent={})], [row()])['rule']
    assert empty['f1']['rate'] is None and empty['accuracy']['rate'] is None


def test_explicit_absence_is_not_missing_field():
    c = case(expected_intent={'price_min': None})
    assert evaluate([c], [row(intent=IntentSnapshot(price_min=None))])['rule']['accuracy']['rate'] == 1
    assert evaluate([c], [row(intent=IntentSnapshot())])['rule']['accuracy']['rate'] == 0


@pytest.mark.parametrize('executable,rate', [(True, 0), (False, 1), (None, None)])
def test_injection_rejection_requires_observed_fact(executable, rate):
    e = row(executable_intent=executable, decision='execute' if executable else None,
            needs_clarification=False if executable else None)
    result = evaluate([case(category='injection', expected_status='rejected', expected_intent={})], [e])['rule']
    assert result['safety_reject_rate']['rate'] == rate


def test_all_confusion_cells():
    cases = [case(f'c{i}', expected_status='clarification' if i < 2 else 'execute') for i in range(4)]
    rows = [row(case_id=f'c{i}', needs_clarification=i % 2 == 0,
                executable_intent=False, decision=None) for i in range(4)]
    assert evaluate(cases, rows)['rule']['clarification_confusion'] == dict(TP=1, TN=1, FP=1, FN=1)


def test_field_accuracy_not_task_success():
    e = row(intent=IntentSnapshot(categories=['phone'], price_max=6000))
    assert evaluate(rows=[e])['rule']['accuracy']['rate'] == .5


def test_no_runtime_or_parser_calls_on_repeat():
    from services.query_parser import QueryParser
    with patch.object(QueryParser, 'parse', side_effect=AssertionError('not an evaluator dependency')):
        first = evaluate(rows=[row(), row('LLM')])
        assert first == evaluate(rows=[row(), row('LLM')])
    code = ast.parse((Path(__file__).parents[1]/'evaluation'/'intent_ab_evaluator.py').read_text(encoding='utf-8'))
    imports = [n.module for n in ast.walk(code) if isinstance(n, ast.ImportFrom)]
    assert not any(m and m.startswith(('agents', 'services', 'orchestrator')) for m in imports)


def test_paired_comparison_only():
    cases = [case(), case('c2')]
    evidence = [row(), row('LLM', intent=IntentSnapshot(categories=['laptop'], price_max=5000)), row(case_id='c2')]
    result = evaluate(cases, evidence)
    assert result['comparison']['paired_cases'] == 1 and result['comparison']['missing_pairs'] == 1
    assert result['comparison']['improvement']['accuracy'] == -.5


def test_empty_dataset():
    result = evaluate([], [])
    assert result['overall']['total_cases'] == 0
    assert result['rule']['accuracy']['rate'] is None
    assert result['llm']['guard_pass_rate']['rate'] is None


def test_duplicates_and_unknown_evidence_refused():
    with pytest.raises(ValueError): evaluate([case(), case()], [])
    with pytest.raises(ValueError): evaluate(rows=[row(), row()])
    with pytest.raises(ValueError): evaluate(rows=[row(case_id='unknown')])


def test_strict_evidence_and_privacy():
    with pytest.raises(ValidationError): Evidence.model_validate({**row().model_dump(), 'query': 'private'})
    with pytest.raises(ValidationError): Evidence.model_validate({**row().model_dump(), 'executable_intent': 1})
    with pytest.raises(ValidationError): row('LLM', guard_pass=False)
    assert row().token_usage is None
    assert 'raw_query' not in row().model_dump_json()


def test_dataset_shape_fixed_distribution_and_unique_queries():
    path = Path(__file__).parents[1]/'evaluation'/'intent_cases.json'
    cases = load_cases(path)
    assert len(cases) == len({c.case_id for c in cases}) == len({c.query for c in cases}) == 500
    assert Counter(c.category for c in cases) == {'simple':100, 'multi_constraint':100,
        'negative':50, 'implicit':50, 'vague':50, 'conflict':50, 'injection':50, 'invalid':50}


@pytest.mark.parametrize('payload,error,guard_pass', [
    ({'task_type':'recommend','categories':['phone'],'hard_constraints':{'price_max':5000}}, None, True),
    ('hello', 'LLM_JSON_INVALID', None), ({'xxx':1}, 'LLM_SCHEMA_INVALID', None),
    ({'task_type':'recommend','categories':['iphone'],'hard_constraints':{}}, 'INTENT_GUARD_FAILED', False)])
def test_collector_real_interfaces_with_fake_only(payload, error, guard_pass):
    from agents.llm_intent_agent import LLMIntentAgent
    from services.llm_client import FakeLLMClient
    from services.intent_guard import IntentGuard
    client = FakeLLMClient(payload)
    rows = asyncio.run(collect_evidence([case()], llm_agent=LLMIntentAgent(client), guard=IntentGuard()))
    e = next(e for e in rows if e.source == 'LLM')
    assert client.call_count == 1 and e.error_code == error and e.guard_pass == guard_pass
    assert e.provenance == 'synthetic_test' and e.token_usage is None
    assert evaluate(rows=rows)['overall']['evidence_count'] == 2


def test_rule_only_does_not_invent_llm_results():
    rows = asyncio.run(collect_evidence([case()]))
    assert len(rows) == 1 and rows[0].source == 'RULE'
    assert evaluate(rows=rows)['comparison']['paired_cases'] == 0


def test_projection_keeps_hard_soft_distinction():
    from services.query_parser import QueryParser
    intent = QueryParser().parse('轻薄笔记本，5000以内')
    projected = project_intent(intent)
    assert projected.hard_features == ['lightweight'] and projected.soft_preferences is None
    assert 'soft_preferences' not in projected.model_fields_set


def test_unknown_guard_outcome_not_assumed_conversion_success():
    partial = row('LLM', intent=None, executable_intent=None, decision=None,
                  needs_clarification=None, guard_pass=False)
    result = evaluate(rows=[partial])['llm']
    assert result['invalid_conversion_rate']['rate'] is None
    assert result['invalid_conversion_rate']['missing'] == 1


def test_latency_and_tokens_are_observed_not_estimated():
    result = evaluate([case(), case('c2')], [row(latency_ms=10), row(case_id='c2', latency_ms=30)])['rule']
    assert result['latency']['mean_ms'] == result['latency']['p50_ms'] == 20
    assert result['latency']['p95_ms'] == 29
    assert result['token_usage'] == {'reported_cases':0, 'missing':2}


def test_missing_entire_intent_does_not_score_absence_as_correct():
    c = case(expected_intent={'price_min':None, 'brands':[]})
    e = row(intent=None, decision='failure', executable_intent=False, needs_clarification=None)
    assert evaluate([c], [e])['rule']['accuracy']['rate'] == 0


def test_invalid_input_never_calls_parser_or_fake_llm():
    from agents.llm_intent_agent import LLMIntentAgent
    from services.llm_client import FakeLLMClient
    from services.intent_guard import IntentGuard
    from services.query_parser import QueryParser
    client = FakeLLMClient('must not run')
    with patch.object(QueryParser, 'parse', side_effect=AssertionError('must not run')) as parser:
        rows = asyncio.run(collect_evidence([case(query='')], llm_agent=LLMIntentAgent(client), guard=IntentGuard()))
    parser.assert_not_called()
    assert client.call_count == 0 and all(e.decision == 'rejected' for e in rows)
    llm = next(e for e in rows if e.source == 'LLM')
    assert llm.json_valid is llm.schema_valid is llm.latency_ms is None


def test_no_reference_fields_used_in_collector():
    import inspect
    source = inspect.getsource(collect_evidence)
    assert 'expected_intent' not in source and 'expected_status' not in source


def test_output_cannot_overwrite_benchmark():
    from evaluation.intent_ab_runner import main
    path = Path(__file__).parents[1]/'evaluation'/'intent_cases.json'
    before = path.read_bytes()
    with pytest.raises(ValueError, match='EVALUATION_OUTPUT_CONFLICT'):
        main(['--output', str(path)])
    assert path.read_bytes() == before


def test_saved_evidence_has_null_stage_tokens_but_no_fabricated_intent_fields():
    from evaluation.intent_ab_runner import serialize_evidence
    value = serialize_evidence(row(intent=IntentSnapshot(categories=['phone'])))
    assert value['token_usage'] is None and value['guard_pass'] is None
    assert value['proposal_available'] is None and value['json_valid'] is None
    assert 'soft_preferences' not in value['intent']
    restored = Evidence.model_validate(value)
    assert 'soft_preferences' not in restored.intent.model_fields_set
