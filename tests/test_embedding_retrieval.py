"""Fixed vectors + real ephemeral Chroma; never downloads or paid services."""
import json
from hashlib import sha256
from unittest.mock import patch
import pytest
from pydantic import ValidationError
from models.embedding_record import EmbeddingRecord
from models.query_intent_schema import ValidatedUserIntent
from models.retrieval_candidate import RetrievalHit, RetrievalError
from services.product_catalog_adapter import CatalogProduct
from services.bm25_retriever import document_text
from services.embedding_service import FakeEmbeddingProvider, SentenceTransformerEmbeddingProvider, validate_vector
from services.vector_store import ChromaVectorStore
from services.semantic_retriever import (SemanticRetriever, SemanticHybridRetriever,
    query_representation, product_content_hash)
from services.retrieval_fusion import RRFFusionRetriever
from services.reranker import FakeReranker


def products():
    return [CatalogProduct(id=pid, name=name, category=category, brand=brand, price=price,
        features=features, description='隔离测试') for pid, name, category, brand, price, features in [
        ('phone', '旅行拍照手机', '手机', '小米', 2000., ['拍照', '旅行']),
        ('apple', '续航手机', '手机', 'Apple', 3000., ['续航']),
        ('expensive', '旅行手机', '手机', '小米', 9000., ['拍照', '旅行']),
        ('laptop', '办公笔记本', '笔记本', '联想', 4000., ['办公'])]]


class Catalog:
    def list_products(self):
        return products()


def intent(**updates):
    raw = dict(raw_query='外出记录风景', effective_query='外出记录风景', categories=['手机'],
        excluded_brands=['Apple'], price_max=5000., confidence=1.0, source='RULE')
    raw.update(updates)
    return ValidatedUserIntent.model_validate(raw)


@pytest.fixture
def components():
    values = {document_text(p): [1., .1] for p in products()}
    values[query_representation(intent())] = [1., 0.]
    provider = FakeEmbeddingProvider(values, dimension=2)
    store = ChromaVectorStore(model_id=provider.model_id, dimension=2)
    dense = SemanticRetriever(provider, store)
    yield provider, store, dense
    store.close()


@pytest.mark.parametrize('v', [[0., 0.], [float('nan'), 1.], [float('inf')], [True, 1.], []])
def test_vector_validation(v):
    with pytest.raises(RetrievalError):
        validate_vector(v)


def test_real_chroma_add_scoped_search_delete(components):
    provider, store, dense = components
    dense.index_products(products())
    hits = store.search([1., 0.], allowed_ids=['phone'], top_k=10)
    assert [h.product_id for h in hits] == ['phone']
    raw = store.collection.get(include=['metadatas', 'embeddings', 'documents'])
    assert raw['documents'] == [None] * len(products())
    assert all(set(meta) == {'product_id', 'model_id', 'content_hash', 'product_metadata'} for meta in raw['metadatas'])
    assert all('query' not in json.loads(meta['product_metadata']) for meta in raw['metadatas'])
    store.delete(['phone'])
    assert store.search([1., 0.], allowed_ids=['phone'], top_k=10) == []


def test_dense_filters_and_query_not_persisted(components):
    provider, store, dense = components
    dense.index_products(products())
    hits = dense.search(intent(), [products()[0]])
    assert [h.product_id for h in hits] == ['phone']
    assert query_representation(intent()) not in json.dumps(store.collection.get())
    assert all('query' not in key for key in dense._indexed)


@pytest.mark.parametrize('index', [1, 2, 3])
def test_scope_violation_rejected_before_embedding(components, index):
    provider, _, dense = components
    before = provider.call_count
    with pytest.raises(RetrievalError, match='SEMANTIC_INVALID_SCOPE'):
        dense.search(intent(), [products()[index]])
    assert provider.call_count == before


def test_feature_scope_preserved(components):
    _, _, dense = components
    with pytest.raises(RetrievalError, match='SEMANTIC_INVALID_SCOPE'):
        dense.search(intent(positive_features=['续航']), [products()[0]])


def test_embedding_failure_no_random_fallback(components):
    provider, _, dense = components
    provider.error = RetrievalError('RETRIEVAL_EMBEDDING_FAILED')
    with pytest.raises(RetrievalError) as caught:
        SemanticHybridRetriever(Catalog(), dense=dense, reranker=FakeReranker()).retrieve(intent())
    assert caught.value.code == 'RETRIEVAL_VECTOR_FAILED'
    assert caught.value.cause_code == 'RETRIEVAL_EMBEDDING_FAILED'
    assert caught.value.evidence.retrieval.result_ids == []


def test_vector_db_failure_explicit(components):
    _, store, dense = components
    dense.index_products(products())
    with patch.object(store, 'search', side_effect=RetrievalError('RETRIEVAL_VECTOR_STORE_FAILED')):
        with pytest.raises(RetrievalError, match='RETRIEVAL_VECTOR_FAILED') as caught:
            SemanticHybridRetriever(Catalog(), dense=dense, reranker=FakeReranker()).retrieve(intent())
    assert caught.value.cause_code == 'RETRIEVAL_VECTOR_STORE_FAILED'


def test_model_dimension_and_record_metadata(components):
    provider, store, _ = components
    with pytest.raises(RetrievalError, match='EMBEDDING_DIMENSION_MISMATCH'):
        store.search([1., 0., 0.], allowed_ids=['phone'], top_k=1)
    record = dict(product_id='phone', embedding=[1., 0.], metadata=products()[0],
        model_id='different', content_hash=product_content_hash(products()[0]))
    with pytest.raises(RetrievalError, match='VECTOR_STORE_SPACE_MISMATCH'):
        store.add([EmbeddingRecord(**record)])
    with pytest.raises(ValidationError):
        EmbeddingRecord(**record, query='private')


def test_rrf_math_sources_and_duplicates():
    a, b = [RetrievalHit(product_id=pid, score=1.) for pid in ['phone', 'apple']]
    result = RRFFusionRetriever().fuse(products(), bm25_candidates=[a, a, b], vector_candidates=[b, a])
    assert result[0].rrf_score == pytest.approx(1 / 61 + 1 / 62)
    assert result[0].product.id == 'apple'  # Deterministic tie by ID.
    assert {r.source for r in result[0].ranks} == {'bm25', 'vector'}
    with pytest.raises(RetrievalError, match='RETRIEVAL_FOREIGN_ID'):
        RRFFusionRetriever().fuse(products(), vector_candidates=[RetrievalHit(product_id='foreign', score=1.)])


def test_full_semantic_fixed_vectors_keeps_business_ranking(components):
    _, _, dense = components
    outcome = SemanticHybridRetriever(Catalog(), dense=dense, reranker=FakeReranker()).retrieve(intent())
    assert [p.product_id for p in outcome.result.products] == ['phone']
    assert outcome.result.products[0].price == 2000.
    assert outcome.evidence.retrieval.filters_applied == ['category', 'price_max', 'excluded_brand']
    assert outcome.evidence.mode == 'injected_fixture'
    assert outcome.evidence.fusion[0].ranks
    assert '外出记录风景' not in outcome.evidence.model_dump_json()


def test_empty_no_backend_calls(components):
    provider, _, dense = components
    outcome = SemanticHybridRetriever(Catalog(), dense=dense, reranker=FakeReranker()).retrieve(intent(price_max=1.))
    assert outcome.result.products == [] and provider.call_count == 0


def test_stale_index_rejected(components):
    _, store, dense = components
    dense.index_products(products())
    raw = store.collection.get(ids=['phone'], include=['metadatas'])['metadatas'][0]
    raw['content_hash'] = '0' * 64
    store.collection.update(ids=['phone'], metadatas=[raw])
    with pytest.raises(RetrievalError, match='SEMANTIC_STALE_OR_FOREIGN_INDEX'):
        dense.search(intent(), [products()[0]])


def test_local_model_path_required_and_no_fake_fallback(tmp_path):
    with pytest.raises(RetrievalError, match='LOCAL_MODEL_NOT_FOUND'):
        SentenceTransformerEmbeddingProvider(tmp_path / 'absent')
    with pytest.raises(RetrievalError, match='LOCAL_MODEL_WEIGHTS_MISSING'):
        SentenceTransformerEmbeddingProvider(tmp_path)


def test_semantic_rerank_failure_has_safe_evidence(components):
    _, _, dense = components
    with pytest.raises(RetrievalError, match='RETRIEVAL_RERANK_FAILED') as caught:
        SemanticHybridRetriever(Catalog(), dense=dense, reranker=FakeReranker(
            error=RetrievalError('RERANKER_INVALID_OUTPUT'))).retrieve(intent())
    assert caught.value.evidence.retrieval.result_ids == []
    assert caught.value.evidence.fusion[0].product_id == 'phone'
    assert products()[0].price == 2000.


def test_benchmark_dataset_metrics_and_no_execution(components):
    from collections import Counter
    from evaluation.semantic_retrieval_benchmark import (load_cases, SemanticCase,
        SemanticBenchmarkEvidence, SemanticRetrievalEvaluator)
    from services.hybrid_product_retriever import HybridProductRetriever
    from services.vector_retriever import FakeVectorRetriever
    dataset = load_cases()
    assert len(dataset) == 1000
    assert Counter(c.category for c in dataset) == dict(exact=200, semantic=300,
        long_context=150, preference=150, negation=100, budget=100)
    _, _, dense = components
    parsed = intent()
    case = SemanticCase(case_id='unit', category='semantic', query=parsed.effective_query,
        intent=parsed, top_k=3, relevance=[{'product_id': 'phone', 'grade': 3}])
    before = HybridProductRetriever(Catalog(), vector=FakeVectorRetriever()).retrieve(parsed, case_id='unit')
    after = SemanticHybridRetriever(Catalog(), dense=dense, reranker=FakeReranker()).retrieve(parsed, case_id='unit')
    rows = [SemanticBenchmarkEvidence(variant='STEP7', retrieval=before.evidence),
        SemanticBenchmarkEvidence(variant='SEMANTIC', retrieval=after.evidence.retrieval, semantic=after.evidence)]
    with patch.object(dense, 'search', side_effect=AssertionError('executed')):
        evaluator = SemanticRetrievalEvaluator()
        report = evaluator.evaluate([case], rows, products=products())
        assert report['after']['recall_at_k']['rate'] == 1
        assert report['after']['semantic_recall']['rate'] == 1
        assert report['rerank_gain']['gain'] == 0
        assert report == evaluator.evaluate([case], rows, products=products())
        empty = evaluator.evaluate([case], [], products=products())
        assert empty['after']['recall_at_k']['rate'] is None
        assert empty['after']['recall_at_k']['missing'] == 1
        assert empty['rerank_gain']['gain'] is None
        # Dense failure happens BEFORE the no-rerank baseline is observed.
        failed_retrieval = after.evidence.retrieval.model_copy(update={
            'result_ids': [], 'fusion_candidates': [], 'status': 'FAILED',
            'error_code': 'RETRIEVAL_VECTOR_FAILED'})
        failed = after.evidence.model_copy(update={'retrieval': failed_retrieval,
            'fusion': [], 'rerank_ids': [], 'without_rerank_ids': []})
        failure_report = evaluator.evaluate([case], [SemanticBenchmarkEvidence(
            variant='SEMANTIC', retrieval=failed_retrieval, semantic=failed)], products=products())
        assert failure_report['rerank_gain']['gain'] is None
        assert failure_report['after']['failure_rate']['rate'] == 1
