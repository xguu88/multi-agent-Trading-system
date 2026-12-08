"""Offline deterministic Ranking and isolated HTTP ordering checks."""
import asyncio
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from models.query_intent_schema import ValidatedUserIntent
from services.product_catalog_adapter import CatalogProduct, ProductCatalogAdapter
from services.product_ranking_service import ProductRankingError, ProductRankingService


def intent(**fields):
    return ValidatedUserIntent(raw_query='测试', effective_query='测试', confidence=1., source='RULE', **fields)


def product(id, **fields):
    return CatalogProduct.model_validate(dict(id=id, name='模拟商品', category='手机',
        brand='模拟品牌', price=3000., features=['拍照'], description='模拟描述', **fields))


def test_camera_feature_ranking():
    camera = product('camera')
    other = camera.model_copy(update={'id':'other', 'features':['续航']})
    assert [p.id for p in ProductRankingService().rank(intent(positive_features=['拍照']), [other,camera])] == ['camera','other']


def test_budget_upper_and_range_proximity():
    a = product('a')
    b = a.model_copy(update={'id':'b','price':4900.})
    ranking = ProductRankingService()
    assert ranking.rank(intent(price_max=5000.), [a,b])[0].id == 'b'
    assert ranking.rank(intent(price_min=2000.,price_max=4000.), [b,a])[0].id == 'a'


def test_category_and_stable_ties():
    phone = product('phone')
    audio = phone.model_copy(update={'id':'audio','category':'耳机'})
    assert ProductRankingService().rank(intent(categories=['手机']), [audio,phone])[0].id == 'phone'
    duplicate_score = phone.model_copy(update={'id':'second'})
    assert [p.id for p in ProductRankingService().rank(intent(), [duplicate_score,phone])] == ['second','phone']


def test_empty_candidates():
    assert ProductRankingService().rank(intent(), []) == []


@pytest.mark.parametrize('updates', [{'price':-1.}, {'price':float('nan')}, {'price':'100'},
    {'features':'拍照'}, {'category':'未知'}, {'name':''}, {'id':' bad '}])
def test_invalid_product_rejected_including_unvalidated_copy(updates):
    with pytest.raises(ProductRankingError, match='RANKING_INVALID_PRODUCT'):
        ProductRankingService().rank(intent(), [product('bad').model_copy(update=updates)])


def test_duplicates_rejected_and_input_not_mutated():
    p = product('p')
    with pytest.raises(ProductRankingError, match='RANKING_DUPLICATE_ID'):
        ProductRankingService().rank(intent(), [p,p])
    snapshot = p.model_dump()
    result = ProductRankingService().rank(intent(), [p])
    result[0].features.append('changed')
    assert p.model_dump() == snapshot


def test_known_weighted_score_and_zero_budget():
    ranking = ProductRankingService()
    assert ranking.score(intent(categories=['手机'],positive_features=['拍照'],price_max=5000.), product('p')) == pytest.approx(.88)
    assert ranking.score(intent(price_max=0.), product('p')) == pytest.approx(.4*.5+.2*.5+.1)


def test_rank_full_candidates_before_top_k():
    from services.product_retrieval_service import CatalogProductAgentPort
    class Retrieval:
        def search_products(self, value):
            return [product('early'), product('best').model_copy(update={'price':4999.})]
    value = intent(categories=['手机'], price_max=5000.)
    result = asyncio.run(CatalogProductAgentPort(Retrieval(), lambda:value, ProductRankingService()).run(
        query=value.effective_query, user_profile=None, num_items=1, strategy=None))
    assert result.products[0].product_id == 'best' and result.products[0].score > 0


def test_ranking_exception_propagates():
    from services.workflow_catalog_adapter import WorkflowCatalogAgentAdapter
    class Broken:
        def rank(self, *args): raise ProductRankingError('RANKING_INVALID_PRODUCT')
    value = intent(categories=['手机'])
    with pytest.raises(ProductRankingError):
        asyncio.run(WorkflowCatalogAgentAdapter(lambda:value, ranking=Broken()).run(
            query=value.effective_query,user_profile=None,num_items=3,strategy=None))


def test_mounted_http_catalog_order_is_ranked(monkeypatch):
    import main
    from routers.workflow_chat import get_workflow_api_service
    from services.query_parser import QueryParser
    from services.product_retrieval_service import ProductRetrievalService
    class FakeSync:
        def __init__(self, **kwargs): pass
        async def sync_all_products(self): return 0
        async def close(self): pass
    monkeypatch.setattr(main, 'InventorySyncService', FakeSync)
    monkeypatch.setattr(main, 'build_recommendation_graph', lambda:object())
    monkeypatch.setattr(main, 'settings', main.settings.model_copy(update={'mcp_enabled':False}))
    monkeypatch.setattr(main, 'close_shared_mcp_client', AsyncMock())
    monkeypatch.setattr(main, 'close_recommendation_memory', AsyncMock())
    # Legacy order tests clear the global override dict; make this HTTP test
    # self-contained and restore its previous dependency configuration afterward.
    monkeypatch.setattr(main.app, 'dependency_overrides', {
        **main.app.dependency_overrides,
        get_workflow_api_service: main._get_isolated_workflow_api_service})
    query = '旅行拍照手机，预算5000以内'
    value = QueryParser().parse(query)
    candidates = ProductRetrievalService(ProductCatalogAdapter()).search_products(value)
    expected = ProductRankingService().rank(value,candidates)
    previous = main.rec_graph
    try:
        with TestClient(main.app) as client:
            response = client.post('/workflow/chat', json={'query':query})
            assert response.status_code == 200
            body = response.json()
            products = body['response']['products']
            assert body['success'] and products
            assert [p['product_id'] for p in products] == [p.id for p in expected[:len(products)]]
            assert [p['product_id'] for p in products] != [p.id for p in candidates[:len(products)]]
            assert [p['score'] for p in products] == sorted([p['score'] for p in products], reverse=True)
            assert client.get('/docs').status_code == 200
    finally:
        main.rec_graph = previous
