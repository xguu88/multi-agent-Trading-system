from collections import Counter
from copy import deepcopy
import json
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from evaluation.capability_rag_evaluator import (
    CapabilityRAGCase, CapabilityRAGEvidence, CapabilityRAGEvaluator,
    collect_retrieval_evidence, load_cases, main,
)
from services.capability_retriever import CapabilityRetriever
from services.workflow_capability_definitions import build_default_registry, DEFAULT_SCHEMA_CATALOG


@pytest.fixture
def snapshot():
    return build_default_registry().freeze()


def case(case_id='case_001', expected=None):
    return CapabilityRAGCase(case_id=case_id, category='capability_selection',
        task_description='商品检索，库存检查', expected_capabilities=expected if expected is not None else
        ['PRODUCT_RETRIEVAL', 'INVENTORY_CHECK'], expected_status='recommend')


def evidence(snapshot, **changes):
    value = dict(case_id='case_001', source='AFTER',
        retrieved_capabilities=['PRODUCT_RETRIEVAL', 'MARKETING_GENERATION'],
        registry_version=snapshot.registry_version, manifest_hash=snapshot.manifest_hash,
        knowledge_version='0' * 64, latency_ms=1.0, provenance='synthetic_test')
    value.update(changes)
    return CapabilityRAGEvidence.model_validate(value)


def test_precision_recall(snapshot):
    report = CapabilityRAGEvaluator().evaluate([case()], [evidence(snapshot)], snapshot=snapshot)
    metrics = report['after']
    assert metrics['retrieval_precision_at_k']['rate'] == .5
    assert metrics['retrieval_recall_at_k']['rate'] == .5
    assert metrics['planner_capability_accuracy']['rate'] is None
    assert metrics['plan_valid_rate']['rate'] is None
    assert metrics['token_cost'] is None


def test_missing_evidence(snapshot):
    report = CapabilityRAGEvaluator().evaluate([case()], [], snapshot=snapshot)
    assert report['after']['retrieval_recall_at_k']['missing'] == 1
    assert report['after']['retrieval_recall_at_k']['rate'] is None
    assert len(report['case_results']) == 1
    assert report['case_results'][0]['after'] is None


@pytest.mark.parametrize('cases,rows', [([], []), ([case(expected=[])], [])])
def test_empty_denominator(snapshot, cases, rows):
    report = CapabilityRAGEvaluator().evaluate(cases, rows, snapshot=snapshot)
    assert report['after']['retrieval_precision_at_k']['rate'] is None
    assert report['comparison']['retrieval_recall_at_k_change'] is None


def test_empty_retrieval_is_observed_not_missing(snapshot):
    row = evidence(snapshot, retrieved_capabilities=[])
    report = CapabilityRAGEvaluator().evaluate([case()], [row], snapshot=snapshot)
    assert report['after']['retrieval_recall_at_k']['rate'] == 0
    assert report['after']['retrieval_recall_at_k']['missing'] == 0
    assert report['after']['retrieval_precision_at_k']['rate'] is None


def test_planner_and_guard_are_separate_actual_observations(snapshot):
    row = evidence(snapshot, planner_selected_capabilities=['PRODUCT_RETRIEVAL', 'PAYMENT'],
        guard_result=False, knowledge_guard_pass=False, error_code='KNOWLEDGE_AUTHORITY_CLAIM')
    report = CapabilityRAGEvaluator().evaluate([case()], [row], snapshot=snapshot)['after']
    assert report['unknown_capability_rate']['rate'] == .5
    assert report['planner_capability_accuracy']['rate'] == pytest.approx(1 / 3)
    assert report['knowledge_conflict_rate']['rate'] == 1
    assert report['plan_valid_rate']['rate'] == 0


def test_failed_case_retained(snapshot):
    row = evidence(snapshot, retrieved_capabilities=None,
        knowledge_guard_pass=False, error_code='UNKNOWN_KNOWLEDGE_CAPABILITY')
    report = CapabilityRAGEvaluator().evaluate([case()], [row], snapshot=snapshot)
    assert report['case_results'][0]['after']['error_code'] == 'UNKNOWN_KNOWLEDGE_CAPABILITY'
    assert report['after']['retrieval_recall_at_k']['missing'] == 1


def test_does_not_execute_runtime_llm_or_retrieve(snapshot):
    row = evidence(snapshot)
    with patch.object(CapabilityRetriever, 'retrieve_context', side_effect=AssertionError('called')), \
         patch('services.llm_client.FakeLLMClient.generate_json', side_effect=AssertionError('called')):
        first = CapabilityRAGEvaluator().evaluate([case()], [row], snapshot=snapshot)
        second = CapabilityRAGEvaluator().evaluate([case()], [row], snapshot=snapshot)
    assert first == second


@pytest.mark.parametrize('change', [{'query': 'sensitive'}, {'latency_ms': '1'},
    {'guard_result': True}, {'retrieved_capabilities': ['bad-name']}])
def test_evidence_schema(snapshot, change):
    with pytest.raises(ValidationError):
        evidence(snapshot, **change)


def test_mismatched_snapshot_duplicate_and_unknown_evidence(snapshot):
    evaluator = CapabilityRAGEvaluator()
    for rows in ([evidence(snapshot, manifest_hash='1' * 64)],
                 [evidence(snapshot), evidence(snapshot)],
                 [evidence(snapshot, case_id='other')]):
        with pytest.raises(ValueError):
            evaluator.evaluate([case()], rows, snapshot=snapshot)


def test_different_knowledge_cannot_compare(snapshot):
    with pytest.raises(ValueError, match='RAG_COMPARISON_KNOWLEDGE_MISMATCH'):
        CapabilityRAGEvaluator().evaluate([case()], [evidence(snapshot),
            evidence(snapshot, source='BEFORE', knowledge_version='1' * 64)], snapshot=snapshot)


def test_paired_not_unpaired_comparison(snapshot):
    cases = [case(), case('case_002')]
    rows = [evidence(snapshot, source='BEFORE', retrieved_capabilities=['PRODUCT_RETRIEVAL']),
            evidence(snapshot, retrieved_capabilities=['PRODUCT_RETRIEVAL', 'INVENTORY_CHECK']),
            evidence(snapshot, case_id='case_002', retrieved_capabilities=[])]
    report = CapabilityRAGEvaluator().evaluate(cases, rows, snapshot=snapshot)
    assert report['comparison']['paired_cases'] == 1
    assert report['comparison']['retrieval_recall_at_k_change'] == .5


def test_duplicates_penalized(snapshot):
    row = evidence(snapshot, retrieved_capabilities=['PRODUCT_RETRIEVAL'] * 2)
    report = CapabilityRAGEvaluator().evaluate([case()], [row], snapshot=snapshot)
    assert report['after']['retrieval_precision_at_k']['rate'] == .5


def test_dataset_exact_distribution():
    cases = load_cases()
    assert len(cases) == 300
    assert len({c.case_id for c in cases}) == 300
    assert Counter(c.category for c in cases) == dict(capability_selection=100,
        dependencies=50, illegal_capability=50, multi_step=50, unknown=50)


def test_collector_does_not_fabricate_planner(snapshot):
    retriever = CapabilityRetriever(snapshot, schema_catalog=DEFAULT_SCHEMA_CATALOG)
    rows = collect_retrieval_evidence([case()], retriever)
    assert len(rows) == 2
    assert all(r.planner_selected_capabilities is None and r.guard_result is None for r in rows)
    assert all('query' not in r.model_dump() and 'description' not in r.model_dump_json() for r in rows)


def test_cli_replay_is_evidence_only(tmp_path, snapshot):
    cases_path = tmp_path / 'cases.json'
    cases_path.write_text(json.dumps([case().model_dump()]), encoding='utf-8')
    rows_path = tmp_path / 'rows.json'
    rows_path.write_text(json.dumps([evidence(snapshot).model_dump()]), encoding='utf-8')
    output = tmp_path / 'report.json'
    with patch.object(CapabilityRetriever, '__init__', side_effect=AssertionError('retrieved')):
        assert main(['--cases', str(cases_path), '--evidence', str(rows_path), '--output', str(output)]) == 0
    assert json.loads(output.read_text(encoding='utf-8'))['total_cases'] == 1
    with pytest.raises(ValueError, match='RAG_REPORT_PATH_CONFLICT'):
        main(['--cases', str(cases_path), '--output', str(cases_path)])
