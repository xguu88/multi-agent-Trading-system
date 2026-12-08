import asyncio
from agents.product_rec_agent import ProductRecAgent
from services.hybrid_retrieval import blend_candidates
from models.schemas import Product


class Source:
    product_repository = None
    async def search_products(self):
        return []
    async def semantic_search_products(self, query, top_k):
        # Deliberately favor an over-budget phone and wrong category.
        return {'hits': [{'product_id': key, 'similarity': score} for key, score in
                         [('P001', 1), ('P003', .99), ('P016', .8), ('STALE', 1)]]}


def test_hybrid_hard_filter_and_no_match():
    agent = ProductRecAgent()
    agent.product_query_service = Source()
    async def run():
        result = await agent.run(query='5000以内手机', num_items=5)
        assert result.success and result.products
        assert all(p.category == '手机' and p.price <= 5000 for p in result.products)
        assert 'STALE' not in [p.product_id for p in result.products]
        empty = await agent.run(query='100以内手机', num_items=5)
        assert empty.products == [] and empty.data['no_matching_products']
    asyncio.run(run())


def test_merge_deduplicates_ids():
    p = Product(product_id='A', name='x', category='x', price=1, score=5)
    assert len(blend_candidates([p, p], {'A': .5}, .2)) == 1


# Step7 isolated retrieval tests. The two original regression tests stay intact.
import hashlib
import pytest
from unittest.mock import patch
from pydantic import ValidationError
from models.query_intent_schema import ValidatedUserIntent
from models.retrieval_candidate import RetrievalHit, RetrievalError
from models.schemas import ProductRecResult
from services.product_catalog_adapter import CatalogProduct
from services.product_ranking_service import ProductRankingService
from services.bm25_retriever import BM25Retriever, BM25RetrievalError
from services.vector_retriever import FakeVectorRetriever, VectorRetrievalError
from services.retrieval_fusion import FusionRetriever
from services.hybrid_product_retriever import HybridProductRetriever, HybridProductAgentPort


class Step7Catalog:
    def __init__(self):
        self.rows = [CatalogProduct(id=key, name=name, category=cat, brand=brand,
            price=price, features=features, description='隔离测试商品') for key, name, cat, brand, price, features in [
            ('cheap', '拍照手机', '手机', '小米', 1000., ['拍照', '旅行']),
            ('apple', '手机', '手机', 'Apple', 2000., ['拍照']),
            ('expensive', '旗舰手机', '手机', '小米', 6000., ['拍照', '旅行']),
            ('laptop', '办公笔记本', '笔记本', '联想', 3000., ['办公'])]]

    def list_products(self):
        return [p.model_copy(deep=True) for p in self.rows]


def step7_intent(query='拍照手机', **kwargs):
    values = dict(raw_query=query, effective_query=query, categories=['手机'],
                  confidence=1.0, source='RULE')
    values.update(kwargs)
    return ValidatedUserIntent.model_validate(values)


def test_step7_bm25_positive_and_empty():
    docs = Step7Catalog().list_products()
    hits = BM25Retriever().retrieve('拍照手机', docs, top_k=3)
    assert hits and hits[0].product_id == 'cheap'
    assert all(h.score > 0 for h in hits)
    assert BM25Retriever().retrieve('火星轨道', docs) == []
    assert BM25Retriever().retrieve('拍照', []) == []


@pytest.mark.parametrize('config', [{'k1': 0}, {'b': 2}, {'b': True}])
def test_step7_bm25_config(config):
    with pytest.raises(RetrievalError):
        BM25Retriever(**config)


def test_step7_fusion_keeps_all_sources_once():
    docs = Step7Catalog().list_products()
    hit = RetrievalHit(product_id='cheap', score=1.)
    fused = FusionRetriever().fuse(docs, keyword_candidates=[hit, hit], bm25_candidates=[hit], vector_candidates=[hit])
    assert len(fused) == 1
    assert fused[0].sources == ['keyword', 'bm25', 'vector']
    assert len(fused[0].channel_scores) == 3


def test_step7_fusion_foreign_id():
    with pytest.raises(RetrievalError, match='RETRIEVAL_FOREIGN_ID'):
        FusionRetriever().fuse(Step7Catalog().list_products(), keyword_candidates=[],
            bm25_candidates=[], vector_candidates=[RetrievalHit(product_id='missing', score=1.)])


def test_step7_hard_filter_before_all_channels():
    vector = FakeVectorRetriever([RetrievalHit(product_id='cheap', score=1.)])
    outcome = HybridProductRetriever(Step7Catalog(), vector=vector).retrieve(
        step7_intent(price_min=500., price_max=5000., excluded_brands=['Apple'], positive_features=['拍照']))
    assert vector.seen_ids == ['cheap']
    assert outcome.evidence.result_ids == ['cheap']
    assert outcome.products[0].price == 1000.
    assert outcome.result.products[0].score == ProductRankingService().score(step7_intent(
        price_min=500., price_max=5000., excluded_brands=['Apple'], positive_features=['拍照']), outcome.products[0])


@pytest.mark.parametrize('foreign', ['expensive', 'apple', 'laptop', 'hallucinated'])
def test_step7_vector_cannot_bypass_filters(foreign):
    vector = FakeVectorRetriever([RetrievalHit(product_id=foreign, score=1.)])
    with pytest.raises(RetrievalError) as caught:
        HybridProductRetriever(Step7Catalog(), vector=vector).retrieve(
            step7_intent(price_max=5000., excluded_brands=['Apple']))
    assert caught.value.code == 'RETRIEVAL_VECTOR_FAILED'
    assert caught.value.cause_code == 'RETRIEVAL_FOREIGN_ID'
    assert caught.value.evidence.status == 'FAILED'
    assert caught.value.evidence.result_ids == []


@pytest.mark.parametrize('error', [VectorRetrievalError('private'), TimeoutError('private'), ConnectionError('private')])
def test_step7_vector_failure_is_not_fake_products(error):
    with pytest.raises(RetrievalError) as caught:
        HybridProductRetriever(Step7Catalog(), vector=FakeVectorRetriever(error=error)).retrieve(step7_intent())
    assert caught.value.code == 'RETRIEVAL_VECTOR_FAILED'
    assert caught.value.evidence.error_code == 'RETRIEVAL_VECTOR_FAILED'
    assert 'private' not in caught.value.evidence.model_dump_json()


def test_step7_bm25_failure():
    class Broken:
        def retrieve(self, *args, **kwargs):
            raise BM25RetrievalError('private')
    with pytest.raises(RetrievalError, match='RETRIEVAL_BM25_FAILED') as caught:
        HybridProductRetriever(Step7Catalog(), vector=FakeVectorRetriever(), bm25=Broken()).retrieve(step7_intent())
    assert caught.value.evidence.status == 'FAILED'


def test_step7_unknown_program_error_propagates():
    with pytest.raises(ArithmeticError):
        HybridProductRetriever(Step7Catalog(), vector=FakeVectorRetriever(
            error=ArithmeticError('program bug'))).retrieve(step7_intent())


def test_step7_empty_does_not_relax_or_call_backend():
    vector = FakeVectorRetriever(error=AssertionError('must not run'))
    outcome = HybridProductRetriever(Step7Catalog(), vector=vector).retrieve(step7_intent(price_max=10.))
    assert outcome.result.success and not outcome.result.products
    assert outcome.evidence.error_code == 'RETRIEVAL_EMPTY_RESULT'
    assert vector.call_count == 0


def test_step7_unknown_query_no_wildcard():
    vector = FakeVectorRetriever(error=AssertionError('must not run'))
    outcome = HybridProductRetriever(Step7Catalog(), vector=vector).retrieve(
        step7_intent('计算卫星轨道', categories=[]))
    assert outcome.products == [] and vector.call_count == 0


def test_step7_negative_features_preserved():
    vector = FakeVectorRetriever()
    outcome = HybridProductRetriever(Step7Catalog(), vector=vector).retrieve(
        step7_intent(negative_features=['旅行']))
    assert vector.seen_ids == ['apple']
    assert outcome.evidence.result_ids == ['apple']


def test_step7_invalid_intent_and_limits():
    service = HybridProductRetriever(Step7Catalog(), vector=FakeVectorRetriever())
    with pytest.raises(RetrievalError, match='RETRIEVAL_INVALID_FILTER'):
        service.retrieve(step7_intent().model_copy(update={'price_max': -1.}))
    for limit in (0, True, 21):
        with pytest.raises(RetrievalError):
            service.retrieve(step7_intent(), top_k=limit)


def test_step7_result_and_evidence_no_sensitive_text():
    query = '秘密测试哨兵 拍照手机'
    service = HybridProductRetriever(Step7Catalog(), vector=FakeVectorRetriever())
    result = service.retrieve(step7_intent(query), top_k=1)
    assert isinstance(result.result, ProductRecResult)
    assert len(result.result.products) == 1
    assert result.evidence.query_hash == hashlib.sha256(query.encode()).hexdigest()
    assert '秘密测试哨兵' not in result.evidence.model_dump_json()
    assert 'embedding' not in result.evidence.model_dump()


def test_step7_ranking_delegation_no_inventory_or_marketing():
    ranking = ProductRankingService()
    with patch.object(ranking, 'rank', wraps=ranking.rank) as ranked, \
         patch('agents.inventory_agent.InventoryAgent.run', side_effect=AssertionError('inventory')), \
         patch('agents.marketing_copy_agent.MarketingCopyAgent.run', side_effect=AssertionError('marketing')):
        HybridProductRetriever(Step7Catalog(), vector=FakeVectorRetriever(), ranking=ranking).retrieve(step7_intent())
    assert ranked.call_count == 1


def test_step7_agent_port_only_opt_in():
    intent = step7_intent()
    port = HybridProductAgentPort(HybridProductRetriever(Step7Catalog(), vector=FakeVectorRetriever()), lambda: intent)
    result = asyncio.run(port.run(query=intent.effective_query, user_profile=None, num_items=2, strategy='relevance'))
    assert isinstance(result, ProductRecResult) and result.products


def test_step7_fake_vector_is_fixed_not_embedding():
    hit = RetrievalHit(product_id='cheap', score=.8)
    vector = FakeVectorRetriever([hit])
    assert vector.retrieve('arbitrary', Step7Catalog().list_products(), top_k=10) == [hit]
    assert vector.call_count == 1


def test_step7_vector_only_path_is_explicit_fixture():
    vector = FakeVectorRetriever([RetrievalHit(product_id='cheap', score=.9)])
    outcome = HybridProductRetriever(Step7Catalog(), vector=vector).retrieve(
        step7_intent('风景记录愿望'))
    assert outcome.evidence.keyword_candidates == []
    assert outcome.evidence.bm25_candidates == []
    assert outcome.evidence.vector_candidates == ['cheap']
    assert outcome.evidence.result_ids == ['cheap']
    assert outcome.evidence.source == 'hybrid_fake_vector'


def test_step7_sql_pushdown_isolated_and_unicode_brand_parity():
    from sqlalchemy import insert, select, event
    from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker
    from models.database_models import ProductModel
    from services.hybrid_product_retriever import SQLProductRetrievalSource
    async def exercise():
        engine = create_async_engine('sqlite+aiosqlite:///:memory:')
        statements = []
        @event.listens_for(engine.sync_engine, 'before_cursor_execute')
        def record(connection, cursor, statement, parameters, context, executemany):
            statements.append(statement)
        try:
            async with engine.begin() as connection:
                # ONLY an ephemeral products table, no inventory/orders/schema migration.
                await connection.run_sync(ProductModel.__table__.create)
                values = [dict(product_id=p.id, name=p.name, category=p.category,
                    brand=p.brand, price=p.price, tags=p.features, description=p.description)
                    for p in Step7Catalog().list_products()]
                values.append(dict(product_id='unicode', name='手机', category='手机',
                    brand='Straße', price=1500., tags=['拍照'], description='临时测试'))
                await connection.execute(insert(ProductModel), values)
            statements.clear()
            sessions = async_sessionmaker(engine)
            async with sessions() as session:
                pending = ProductModel(product_id='pending', name='手机', category='手机',
                    brand='小米', price=999., tags=['拍照'], description='不应被读取接口flush')
                session.add(pending)
                intent = step7_intent(price_min=500., price_max=5000., brands=['小米'], excluded_brands=['Apple'])
                vector = FakeVectorRetriever()
                result = await HybridProductRetriever(Step7Catalog(), vector=vector).retrieve_from_sql(
                    intent, session=session)
                assert vector.seen_ids == ['cheap']
                assert result.evidence.result_ids == ['cheap']
                sql = statements[-1]
                assert 'products.category IN' in sql and 'products.brand IN' in sql
                assert 'products.price >=' in sql and 'products.price <=' in sql
                assert 'inventory' not in sql.lower() and '小米' not in sql  # Bound parameters, no interpolation.
                unicode = await SQLProductRetrievalSource(session).read_products(step7_intent(brands=['STRASSE']))
                assert [p.id for p in unicode] == ['unicode']
                excluded = await SQLProductRetrievalSource(session).read_products(step7_intent(excluded_brands=['STRASSE']))
                assert 'unicode' not in [p.id for p in excluded]
                assert statements and all(r.lstrip().upper().startswith('SELECT') for r in statements)
                assert pending in session.new
        finally:
            await engine.dispose()
    asyncio.run(exercise())


def test_step7_sql_source_failure_no_mock_fallback():
    from sqlalchemy.exc import OperationalError
    from services.hybrid_product_retriever import SQLProductRetrievalSource
    class BrokenSession:
        async def execute(self, statement):
            raise OperationalError('synthetic', {}, RuntimeError('private'))
    with pytest.raises(RetrievalError, match='RETRIEVAL_SOURCE_FAILED'):
        asyncio.run(SQLProductRetrievalSource(BrokenSession()).read_products(step7_intent()))
