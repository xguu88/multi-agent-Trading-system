"""Opt-in product retrieval only. No Workflow/Agent/DB/Redis initialization."""
import hashlib
import json
from time import perf_counter
from pydantic import ValidationError

from models.planner_schema import validate_intent
from models.retrieval_candidate import RetrievalError, RetrievalHit
from models.retrieval_evidence import RetrievalEvidence, RetrievalOutcome
from models.schemas import Product, ProductRecResult
from services.bm25_retriever import BM25Retriever, BM25RetrievalError, tokenize, document_text, validate_documents
from services.product_ranking_service import ProductRankingService
from services.product_retrieval_service import ProductRetrievalService, ProductRetrievalError
from services.retrieval_fusion import FusionRetriever
from services.vector_retriever import FakeVectorRetriever, VectorRetrievalError, VectorRetriever


def catalog_hash(products):
    values = [p.model_dump(mode='json') for p in sorted(products, key=lambda p: p.id)]
    return hashlib.sha256(json.dumps(values, sort_keys=True, ensure_ascii=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def filter_names(intent):
    return [name for name, active in (
        ('category', bool(intent.categories)), ('price_min', intent.price_min is not None),
        ('price_max', intent.price_max is not None), ('brand', bool(intent.brands)),
        ('excluded_brand', bool(intent.excluded_brands)),
        ('positive_features', bool(intent.positive_features)),
        ('negative_features', bool(intent.negative_features)), ('occasion', intent.occasion is not None)) if active]


class _SnapshotCatalog:
    def __init__(self, products):
        self.products = products

    def list_products(self):
        return [p.model_copy(deep=True) for p in self.products]


class SQLProductRetrievalSource:
    """Optional read-only SQL source; caller owns an existing AsyncSession.

    No engine, schema creation, Repository fallback or inventory relationship.
    Python casefold of DISTINCT brand metadata preserves the existing Unicode
    semantics (SQLite LOWER alone is insufficient). Product facts themselves
    are selected only AFTER the resulting parameterized brand/price/category
    predicates. Feature/occasion rules are still delegated to the old service.
    """
    def __init__(self, session):
        self.session = session

    async def read_products(self, intent):
        from sqlalchemy import select
        from sqlalchemy.exc import SQLAlchemyError
        from models.database_models import ProductModel
        from services.product_catalog_adapter import CatalogProduct
        try:
            intent = validate_intent(intent)
        except (ValidationError, ValueError, TypeError) as exc:
            raise RetrievalError('RETRIEVAL_INVALID_FILTER') from exc
        if intent.needs_clarification:
            raise RetrievalError('RETRIEVAL_INVALID_FILTER', cause_code='INTENT_NEEDS_CLARIFICATION')
        predicates = []
        if intent.categories:
            predicates.append(ProductModel.category.in_(intent.categories))
        if intent.price_min is not None:
            predicates.append(ProductModel.price >= intent.price_min)
        if intent.price_max is not None:
            predicates.append(ProductModel.price <= intent.price_max)
        try:
            if intent.brands or intent.excluded_brands:
                response = await self.session.execute(select(ProductModel.brand).where(*predicates).distinct().limit(2001)
                    .execution_options(autoflush=False))
                brands = list(response.scalars().all())
                if len(brands) > 2000:
                    raise RetrievalError('RETRIEVAL_SOURCE_TOO_LARGE')
                required = {b.casefold() for b in intent.brands}
                excluded = {b.casefold() for b in intent.excluded_brands}
                allowed = [b for b in brands if isinstance(b, str)
                    and (not required or b.casefold() in required) and b.casefold() not in excluded]
                predicates.append(ProductModel.brand.in_(allowed))
            statement = select(ProductModel.product_id.label('id'), ProductModel.name,
                ProductModel.category, ProductModel.brand, ProductModel.price,
                ProductModel.tags.label('features'), ProductModel.description).where(*predicates)
            response = await self.session.execute(statement.order_by(ProductModel.id).limit(2001)
                .execution_options(autoflush=False))
            rows = response.mappings().all()
        except SQLAlchemyError as exc:
            raise RetrievalError('RETRIEVAL_SOURCE_FAILED') from exc
        if len(rows) > 2000:
            raise RetrievalError('RETRIEVAL_SOURCE_TOO_LARGE')
        try:
            products = [CatalogProduct.model_validate(dict(row)) for row in rows]
        except ValidationError as exc:
            raise RetrievalError('RETRIEVAL_INVALID_DOCUMENTS') from exc
        return ProductRetrievalService(_SnapshotCatalog(products)).search_products(intent)


class HybridProductRetriever:
    def __init__(self, catalog, *, vector: VectorRetriever, ranking=None, bm25=None,
                 channel_limit=100):
        if not callable(getattr(vector, 'retrieve', None)):
            raise RetrievalError('RETRIEVAL_VECTOR_REQUIRED')
        if type(channel_limit) is not int or not 1 <= channel_limit <= 2000:
            raise RetrievalError('RETRIEVAL_INVALID_LIMIT')
        self.catalog, self.vector = catalog, vector
        self.ranking = ranking if ranking is not None else ProductRankingService()
        self.bm25 = bm25 if bm25 is not None else BM25Retriever()
        self.fusion, self.channel_limit = FusionRetriever(), channel_limit

    async def retrieve_from_sql(self, intent, *, session, top_k=3, case_id='isolated'):
        """Explicit SQL DI entry, never selected automatically by Runtime."""
        if type(top_k) is not int or not 1 <= top_k <= 20:
            raise RetrievalError('RETRIEVAL_INVALID_FILTER', cause_code='RETRIEVAL_INVALID_LIMIT')
        documents = await SQLProductRetrievalSource(session).read_products(intent)
        return HybridProductRetriever(_SnapshotCatalog(documents), vector=self.vector,
            ranking=self.ranking, bm25=self.bm25, channel_limit=self.channel_limit).retrieve(
                intent, top_k=top_k, case_id=case_id)

    def retrieve(self, intent, *, top_k=3, case_id='isolated') -> RetrievalOutcome:
        start = perf_counter()
        if type(top_k) is not int or not 1 <= top_k <= 20:
            raise RetrievalError('RETRIEVAL_INVALID_FILTER', cause_code='RETRIEVAL_INVALID_LIMIT')
        try:
            intent = validate_intent(intent)
        except (ValidationError, ValueError, TypeError) as exc:
            raise RetrievalError('RETRIEVAL_INVALID_FILTER') from exc
        if intent.needs_clarification:
            raise RetrievalError('RETRIEVAL_INVALID_FILTER', cause_code='INTENT_NEEDS_CLARIFICATION')
        products = validate_documents(self.catalog.list_products())
        fingerprint = catalog_hash(products)
        keyword, bm25, vector, fused = [], [], [], []
        source = 'hybrid_fake_vector' if isinstance(self.vector, FakeVectorRetriever) else 'hybrid_vector_port'

        def evidence(result_ids, status, code=None):
            return RetrievalEvidence(case_id=case_id,
                query_hash=hashlib.sha256(intent.effective_query.encode('utf-8')).hexdigest(),
                catalog_hash=fingerprint, top_k=top_k, filters_applied=filter_names(intent),
                keyword_candidates=[h.product_id for h in keyword], bm25_candidates=[h.product_id for h in bm25],
                vector_candidates=[h.product_id for h in vector], fusion_candidates=[c.product.id for c in fused],
                result_ids=result_ids, latency_ms=(perf_counter() - start) * 1000,
                source=source, status=status, error_code=code)

        def fail(code, exc):
            raise RetrievalError(code, cause_code=getattr(exc, 'code', type(exc).__name__),
                                 evidence=evidence([], 'FAILED', code)) from exc

        # Reuse ALL current production Catalog filters before any recall call.
        # This isolated adapter is in-memory, NOT an unimplemented SQL pushdown.
        try:
            allowed = ProductRetrievalService(_SnapshotCatalog(products)).search_products(intent)
        except ProductRetrievalError as exc:
            fail('RETRIEVAL_INVALID_FILTER', exc)
        # No actionable target: no wildcard recommendation for unknown tasks.
        if not (intent.categories or intent.brands or intent.positive_features or intent.occasion):
            allowed = []
        if allowed:
            terms = set(tokenize(intent.effective_query))
            for product in allowed:
                score = len(terms & set(tokenize(document_text(product))))
                if score:
                    keyword.append(RetrievalHit(product_id=product.id, score=float(score)))
            keyword = sorted(keyword, key=lambda h: (-h.score, h.product_id))[:self.channel_limit]

            def validate_hits(hits):
                if not isinstance(hits, list) or len(hits) > self.channel_limit:
                    raise RetrievalError('RETRIEVAL_INVALID_HITS')
                permitted = {p.id for p in allowed}
                if any(not isinstance(h, RetrievalHit) for h in hits):
                    raise RetrievalError('RETRIEVAL_INVALID_HITS')
                values = [RetrievalHit.model_validate(h.model_dump()) for h in hits]
                if any(h.product_id not in permitted for h in values):
                    raise RetrievalError('RETRIEVAL_FOREIGN_ID')
                return values
            try:
                bm25 = validate_hits(self.bm25.retrieve(intent.effective_query,
                    [p.model_copy(deep=True) for p in allowed], top_k=self.channel_limit))
            except (BM25RetrievalError, RetrievalError, ValidationError, TimeoutError, ConnectionError) as exc:
                fail('RETRIEVAL_BM25_FAILED', exc)
            try:
                vector = validate_hits(self.vector.retrieve(intent.effective_query,
                    [p.model_copy(deep=True) for p in allowed], top_k=self.channel_limit))
            except (VectorRetrievalError, RetrievalError, ValidationError, TimeoutError, ConnectionError) as exc:
                fail('RETRIEVAL_VECTOR_FAILED', exc)
            fused = self.fusion.fuse(allowed, keyword_candidates=keyword,
                bm25_candidates=bm25, vector_candidates=vector)
        # Recall scores never replace business scores or change Ranking rules.
        selected = self.ranking.rank(intent, [c.product for c in fused])[:top_k]
        result = ProductRecResult(products=[Product(product_id=p.id, name=p.name,
            category=p.category, brand=p.brand, price=p.price, tags=list(p.features),
            description=p.description, score=self.ranking.score(intent, p)) for p in selected],
            recall_strategy='isolated_hybrid', data={'no_matching_products': not selected})
        return RetrievalOutcome(products=selected, result=result,
            evidence=evidence([p.id for p in selected], 'SUCCESS' if selected else 'EMPTY',
                              None if selected else 'RETRIEVAL_EMPTY_RESULT'))


HybridRetrievalService = HybridProductRetriever


class HybridProductAgentPort:
    """Opt-in DI seam only, compatible with the existing ProductRecResult port."""
    def __init__(self, retrieval, intent_reader):
        self.retrieval, self.intent_reader = retrieval, intent_reader

    async def run(self, *, query, user_profile, num_items, strategy):
        intent = self.intent_reader()
        if query != intent.effective_query or user_profile is not None or strategy not in (None, 'relevance'):
            raise RetrievalError('RETRIEVAL_INVALID_FILTER')
        return self.retrieval.retrieve(intent, top_k=num_items).result
