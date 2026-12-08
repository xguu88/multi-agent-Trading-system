"""Isolated dense/RRF/rerank path; no production composition changes."""
from copy import deepcopy
from hashlib import sha256
import json
from time import perf_counter
from pydantic import ValidationError

from models.embedding_record import EmbeddingRecord
from models.planner_schema import validate_intent
from models.retrieval_candidate import RetrievalError, RetrievalHit
from models.retrieval_evidence import RetrievalEvidence
from models.rerank_candidate import SemanticEvidence, SemanticRetrievalOutcome, FusionEvidence
from models.schemas import Product, ProductRecResult
from services.bm25_retriever import BM25Retriever, BM25RetrievalError, validate_documents, document_text
from services.hybrid_product_retriever import _SnapshotCatalog, catalog_hash, filter_names
from services.product_retrieval_service import ProductRetrievalService
from services.product_ranking_service import ProductRankingService
from services.retrieval_fusion import RRFFusionRetriever
from services.reranker import checked_rerank, CrossEncoderReranker
from services.embedding_service import SentenceTransformerEmbeddingProvider


def product_content_hash(product):
    return sha256(json.dumps(product.model_dump(mode='json'), sort_keys=True,
        separators=(',', ':'), ensure_ascii=True).encode()).hexdigest()


def query_representation(intent):
    # Explicit CURRENT intent first; no history/Memory and no query persistence.
    return json.dumps({'categories': intent.categories, 'brands': intent.brands,
        'excluded_brands': intent.excluded_brands, 'positive_features': intent.positive_features,
        'negative_features': intent.negative_features, 'occasion': intent.occasion,
        'request': intent.effective_query}, ensure_ascii=False)


class SemanticRetriever:
    def __init__(self, provider, store, *, min_similarity=0.):
        if type(min_similarity) not in (int, float) or not -1 <= min_similarity <= 1:
            raise RetrievalError('SEMANTIC_CONFIG_INVALID')
        if provider.model_id != store.model_id or provider.dimension != store.dimension:
            raise RetrievalError('VECTOR_STORE_SPACE_MISMATCH')
        self.provider, self.store, self.min_similarity = provider, store, min_similarity
        self._indexed = {}  # Product hashes only; NEVER query text/vector.

    def index_products(self, products):
        products = validate_documents(products)
        changed = [p for p in products if self._indexed.get(p.id) != product_content_hash(p)]
        if not changed:
            return
        vectors = self.provider.embed_many([document_text(p) for p in changed])
        if len(vectors) != len(changed):
            raise RetrievalError('EMBEDDING_INVALID_OUTPUT')
        records = [EmbeddingRecord(product_id=p.id, embedding=v, metadata=p,
            model_id=self.provider.model_id, content_hash=product_content_hash(p)) for p, v in zip(changed, vectors)]
        self.store.add(records)
        self._indexed.update({r.product_id: r.content_hash for r in records})

    def search(self, intent, allowed_products, *, top_k=100):
        try:
            intent = validate_intent(intent)
        except (ValueError, TypeError, ValidationError) as exc:
            raise RetrievalError('RETRIEVAL_INVALID_FILTER') from exc
        if intent.needs_clarification or type(top_k) is not int or not 1 <= top_k <= 2000:
            raise RetrievalError('RETRIEVAL_INVALID_FILTER')
        products = validate_documents(allowed_products)
        checked = ProductRetrievalService(_SnapshotCatalog(products)).search_products(intent)
        if {p.id for p in checked} != {p.id for p in products}:
            raise RetrievalError('SEMANTIC_INVALID_SCOPE')
        if not products:
            return []
        self.index_products(products)
        text = query_representation(intent)
        prefix = getattr(self.provider, 'query_prefix', '')
        vector = self.provider.embed(prefix + text)
        hits = self.store.search(vector, allowed_ids=[p.id for p in products], top_k=top_k)
        expected = {p.id: product_content_hash(p) for p in products}
        if len({h.product_id for h in hits}) != len(hits) or len(hits) > top_k:
            raise RetrievalError('VECTOR_STORE_INVALID_OUTPUT')
        result = []
        for hit in hits:
            if expected.get(hit.product_id) != hit.content_hash:
                raise RetrievalError('SEMANTIC_STALE_OR_FOREIGN_INDEX')
            if hit.similarity >= self.min_similarity:
                # Rank monotonic conversion [-1,1] -> [0,1]; not business scores.
                result.append(RetrievalHit(product_id=hit.product_id, score=(hit.similarity + 1) / 2))
        return result


class SemanticHybridRetriever:
    def __init__(self, catalog, *, dense: SemanticRetriever, reranker, ranking=None,
                 bm25=None, channel_limit=100, rrf_k=60):
        if type(channel_limit) is not int or not 1 <= channel_limit <= 2000:
            raise RetrievalError('RETRIEVAL_INVALID_LIMIT')
        self.catalog, self.dense, self.reranker = catalog, dense, reranker
        self.ranking = ranking if ranking is not None else ProductRankingService()
        self.bm25 = bm25 if bm25 is not None else BM25Retriever()
        self.channel_limit, self.fusion = channel_limit, RRFFusionRetriever(k=rrf_k)

    def retrieve(self, intent, *, top_k=3, case_id='isolated'):
        start = perf_counter()
        try:
            intent = validate_intent(intent)
        except (ValueError, TypeError, ValidationError) as exc:
            raise RetrievalError('RETRIEVAL_INVALID_FILTER') from exc
        if intent.needs_clarification or type(top_k) is not int or not 1 <= top_k <= 20:
            raise RetrievalError('RETRIEVAL_INVALID_FILTER')
        all_products = validate_documents(self.catalog.list_products())
        allowed = ProductRetrievalService(_SnapshotCatalog(all_products)).search_products(intent)
        if not (intent.categories or intent.brands or intent.positive_features or intent.occasion):
            allowed = []
        bm25, vector, fused, rerank_ids, without = [], [], [], [], []
        dense_ms = rerank_ms = 0.
        mode = ('local_model' if isinstance(self.dense.provider, SentenceTransformerEmbeddingProvider)
                and isinstance(self.reranker, CrossEncoderReranker) else 'injected_fixture')

        def evidence(ids, status, code=None):
            return SemanticEvidence(retrieval=RetrievalEvidence(case_id=case_id,
                query_hash=sha256(intent.effective_query.encode()).hexdigest(), catalog_hash=catalog_hash(all_products),
                top_k=top_k, filters_applied=filter_names(intent), keyword_candidates=[],
                bm25_candidates=[h.product_id for h in bm25], vector_candidates=[h.product_id for h in vector],
                fusion_candidates=[c.product.id for c in fused], result_ids=ids,
                latency_ms=(perf_counter() - start) * 1000, source='hybrid_vector_port',
                status=status, error_code=code), fusion=[FusionEvidence(product_id=c.product.id,
                    ranks=c.ranks, rrf_score=c.rrf_score) for c in fused], rerank_ids=rerank_ids,
                without_rerank_ids=without, embedding_model_id=self.dense.provider.model_id,
                reranker_model_id=self.reranker.model_id, mode=mode,
                dense_latency_ms=dense_ms, rerank_latency_ms=rerank_ms)

        def fail(code, exc):
            raise RetrievalError(code, cause_code=getattr(exc, 'code', type(exc).__name__),
                evidence=evidence([], 'FAILED', code)) from exc

        if allowed:
            try:
                bm25 = self.bm25.retrieve(intent.effective_query, deepcopy(allowed), top_k=self.channel_limit)
                if any(h.product_id not in {p.id for p in allowed} for h in bm25):
                    raise RetrievalError('RETRIEVAL_FOREIGN_ID')
            except (BM25RetrievalError, RetrievalError, TimeoutError, ConnectionError) as exc:
                fail('RETRIEVAL_BM25_FAILED', exc)
            tick = perf_counter()
            try:
                vector = self.dense.search(intent, deepcopy(allowed), top_k=self.channel_limit)
            except (RetrievalError, TimeoutError, ConnectionError) as exc:
                dense_ms = (perf_counter() - tick) * 1000
                fail('RETRIEVAL_VECTOR_FAILED', exc)
            dense_ms = (perf_counter() - tick) * 1000
            fused = self.fusion.fuse(allowed, bm25_candidates=bm25, vector_candidates=vector)
        candidates = [c.product for c in fused]
        # Observe rerank gain AFTER identical business ranking, not a new scoring rule.
        without = [p.id for p in self.ranking.rank(intent, candidates)[:top_k]]
        tick = perf_counter()
        try:
            reordered = checked_rerank(self.reranker, query_representation(intent), candidates) if candidates else []
        except (RetrievalError, TimeoutError, ConnectionError) as exc:
            rerank_ms = (perf_counter() - tick) * 1000
            fail('RETRIEVAL_RERANK_FAILED', exc)
        rerank_ms = (perf_counter() - tick) * 1000
        rerank_ids = [p.id for p in reordered]
        selected = self.ranking.rank(intent, reordered)[:top_k]
        result = ProductRecResult(products=[Product(product_id=p.id, name=p.name, category=p.category,
            brand=p.brand, price=p.price, tags=list(p.features), description=p.description,
            score=self.ranking.score(intent, p)) for p in selected], recall_strategy='isolated_semantic_hybrid',
            data={'no_matching_products': not selected})
        return SemanticRetrievalOutcome(products=selected, result=result,
            evidence=evidence([p.id for p in selected], 'SUCCESS' if selected else 'EMPTY',
                              None if selected else 'RETRIEVAL_EMPTY_RESULT'))
