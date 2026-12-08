import hashlib
import json
from collections import Counter
from unittest.mock import patch

import pytest
from pydantic import ValidationError
from models.query_intent_schema import ValidatedUserIntent
from models.retrieval_evidence import RetrievalEvidence
from evaluation.retrieval_benchmark import RetrievalBenchmarkEvaluator, RetrievalCase, load_cases, main
from services.product_catalog_adapter import ProductCatalogAdapter
from services.hybrid_product_retriever import catalog_hash


def catalog():
    return ProductCatalogAdapter().list_products()


def case():
    q = '拍照手机'
    return RetrievalCase(case_id='unit_001', category='exact', query=q,
        intent=ValidatedUserIntent(raw_query=q, effective_query=q, categories=['手机'],
            price_max=5000., confidence=1.0, source='RULE'), top_k=3,
        relevance=[{'product_id': 'phone001', 'grade': 3}, {'product_id': 'phone002', 'grade': 1}])


def row(**updates):
    value = dict(case_id='unit_001', query_hash=hashlib.sha256(case().query.encode()).hexdigest(),
        catalog_hash=catalog_hash(catalog()), top_k=3, filters_applied=['category', 'price_max'],
        keyword_candidates=['phone001'], bm25_candidates=[], vector_candidates=[],
        fusion_candidates=['phone001', 'phone002', 'phone003'], result_ids=['phone003', 'phone001'],
        latency_ms=1., source='hybrid_fake_vector', status='SUCCESS', error_code=None)
    value.update(updates)
    return RetrievalEvidence.model_validate(value)


def test_retrieval_metrics_hand_calculated():
    metrics = RetrievalBenchmarkEvaluator().evaluate([case()], [row()], products=catalog())['after']
    assert metrics['recall_at_k']['rate'] == .5
    assert metrics['precision_at_k']['rate'] == .5
    assert metrics['mrr']['rate'] == .5
    from math import log2
    assert metrics['ndcg_at_k']['rate'] == pytest.approx((7 / log2(3)) / (7 + 1 / log2(3)))
    assert metrics['constraint_violation_rate']['rate'] == 0
    assert metrics['candidate_diversity']['rate'] == pytest.approx(1 / 3)
    assert metrics['coverage']['rate'] == pytest.approx(2 / 60)


def test_constraint_violation_and_foreign_id_retained():
    evidence = row(result_ids=['laptop001', 'ghost'], fusion_candidates=['laptop001', 'ghost'])
    report = RetrievalBenchmarkEvaluator().evaluate([case()], [evidence], products=catalog())
    assert report['after']['constraint_violation_rate']['rate'] == 1
    assert report['case_results'][0]['after']['result_ids'] == ['laptop001', 'ghost']


def test_missing_and_empty_data():
    report = RetrievalBenchmarkEvaluator().evaluate([case()], [], products=catalog())
    assert report['after']['recall_at_k']['missing'] == 1
    assert report['after']['recall_at_k']['rate'] is None
    assert report['case_results'][0]['after'] is None
    empty = RetrievalBenchmarkEvaluator().evaluate([], [], products=[])
    assert empty['after']['coverage']['rate'] is None
    assert empty['after']['latency_ms']['mean'] is None


def test_empty_and_failed_observed_not_missing():
    for status, error in [('EMPTY', 'RETRIEVAL_EMPTY_RESULT'), ('FAILED', 'RETRIEVAL_VECTOR_FAILED')]:
        evidence = row(result_ids=[], status=status, error_code=error)
        report = RetrievalBenchmarkEvaluator().evaluate([case()], [evidence], products=catalog())
        assert report['after']['recall_at_k']['rate'] == 0
        assert report['after']['empty_result_rate']['rate'] == 1
        assert report['after']['recall_at_k']['missing'] == 0
        assert report['case_results'][0]['after']['error_code'] == error


def test_evaluator_does_not_execute_retrieval_ranking_or_llm():
    evidence = row()
    with patch('services.hybrid_product_retriever.HybridProductRetriever.retrieve', side_effect=AssertionError('retrieval')), \
         patch('services.product_retrieval_service.ProductRetrievalService.search_products', side_effect=AssertionError('filter')), \
         patch('services.product_ranking_service.ProductRankingService.rank', side_effect=AssertionError('ranking')), \
         patch('services.llm_client.FakeLLMClient.generate_json', side_effect=AssertionError('llm')):
        first = RetrievalBenchmarkEvaluator().evaluate([case()], [evidence], products=catalog())
        assert first == RetrievalBenchmarkEvaluator().evaluate([case()], [evidence], products=catalog())


@pytest.mark.parametrize('changes', [{'query': 'secret'}, {'top_k': '3'}, {'latency_ms': -1.},
    {'result_ids': ['phone001', 'phone001']}, {'result_ids': ['unknown']}])
def test_evidence_strict(changes):
    with pytest.raises(ValidationError):
        row(**changes)


@pytest.mark.parametrize('changes', [{'query_hash': '0' * 64}, {'catalog_hash': '0' * 64},
    {'top_k': 2}, {'case_id': 'other'}])
def test_context_mismatch_rejected(changes):
    with pytest.raises(ValueError):
        RetrievalBenchmarkEvaluator().evaluate([case()], [row(**changes)], products=catalog())


def test_duplicate_evidence_rejected():
    with pytest.raises(ValueError):
        RetrievalBenchmarkEvaluator().evaluate([case()], [row(), row()], products=catalog())


def test_paired_comparison():
    after = row(result_ids=['phone001', 'phone002'])
    before = row(source='catalog_exact', result_ids=['phone003'])
    report = RetrievalBenchmarkEvaluator().evaluate([case()], [before, after], products=catalog())
    assert report['comparison']['recall_at_k_change'] == 1
    assert report['comparison']['paired_cases'] == 1


def test_dataset_distribution_and_query_bounds():
    cases = load_cases()
    assert len(cases) == 500 and len({c.case_id for c in cases}) == 500
    assert Counter(c.category for c in cases) == dict(exact=100, semantic=100,
        long_text=100, negation=50, budget=50, combined=50, unknown=50)
    assert all(len(c.query) > 1000 for c in cases if c.category == 'long_text')


def test_replay_uses_evidence_only_and_cannot_overwrite_inputs(tmp_path):
    case_path, evidence_path, output = (tmp_path / name for name in ('cases.json', 'evidence.json', 'report.json'))
    case_path.write_text(json.dumps([case().model_dump()]), encoding='utf-8')
    evidence_path.write_text(json.dumps([row().model_dump()]), encoding='utf-8')
    with patch('services.hybrid_product_retriever.HybridProductRetriever.retrieve', side_effect=AssertionError('called')):
        assert main(['--cases', str(case_path), '--evidence', str(evidence_path), '--output', str(output)]) == 0
    assert json.loads(output.read_text(encoding='utf-8'))['total_cases'] == 1
    with pytest.raises(ValueError, match='RETRIEVAL_REPORT_PATH_CONFLICT'):
        main(['--cases', str(case_path), '--output', str(case_path)])
