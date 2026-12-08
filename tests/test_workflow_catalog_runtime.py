"""Stage7.2 offline Catalog injection; no real business dependencies."""
import asyncio
import pytest

from scripts.run_workflow_demo import offline_dependencies, run_demo
from services.product_catalog_adapter import ProductCatalogAdapter, ProductCatalogError
from services.query_parser import QueryParser


@pytest.mark.parametrize('query', ['4000左右手机', '4000附近手机', '大概4000手机', '预算大概4000左右手机'])
def test_approximate_budget(query):
    intent = QueryParser().parse(query)
    assert not intent.needs_clarification
    assert intent.price_min == 3600 and intent.price_max == 4400


@pytest.mark.parametrize('query', ['4000左右以内手机', '4000左右手机预算5000以内'])
def test_compound_budget_clarifies(query):
    assert QueryParser().parse(query).needs_clarification


@pytest.mark.parametrize('query,feature', [('学生党笔记本6000以内','学生'), ('学习笔记本','学习'), ('办公笔记本','办公')])
def test_feature_vocabulary(query, feature):
    intent = QueryParser().parse(query)
    assert not intent.needs_clarification and intent.positive_features == [feature]


def test_catalog_runtime_uses_validated_intent_and_metadata():
    class Spy:
        def __init__(self): self.intent = None
        def search_products(self, intent):
            from services.product_retrieval_service import ProductRetrievalService
            self.intent = intent
            return ProductRetrievalService(ProductCatalogAdapter()).search_products(intent)
    spy = Spy()
    output = asyncio.run(run_demo('旅行拍照手机，预算5000以内', **offline_dependencies(mode='catalog', retrieval=spy)))
    assert output['success']
    assert spy.intent.price_max == 5000 and spy.intent.occasion == '旅行'
    catalog = {p.id: p for p in ProductCatalogAdapter().list_products()}
    for product in output['response']['products']:
        row = catalog[product['product_id']]
        assert product['price'] == row.price and product['tags'] == row.features
    assert output['response']['products']


def test_catalog_failure_does_not_fallback_to_demo():
    class Broken:
        def search_products(self, intent): raise ProductCatalogError('CATALOG_INVALID_JSON')
    result = asyncio.run(run_demo('推荐手机', **offline_dependencies(mode='catalog', retrieval=Broken())))
    assert not result['success'] and result['error_code'] == 'AGENT_ERROR'
    assert result['response'] is None


def test_empty_catalog_candidates_are_not_refilled():
    result = asyncio.run(run_demo('手机预算0以内', **offline_dependencies(mode='catalog')))
    assert result['success'] and result['response']['products'] == []


def test_mock_default_remains_compatible():
    result = asyncio.run(run_demo('推荐手机', **offline_dependencies()))
    assert result['success']
    assert all(p['product_id'].startswith('DEMO_') for p in result['response']['products'])


def test_unknown_mode_rejected():
    with pytest.raises(ValueError, match='WORKFLOW_PRODUCT_MODE_UNSUPPORTED'):
        offline_dependencies(mode='unknown')
