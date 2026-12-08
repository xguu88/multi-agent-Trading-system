import asyncio
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient
import pytest

from models.query_intent_schema import ValidatedUserIntent, ClarificationResult
from models.schemas import InventoryResult, StockState
from services.product_catalog_adapter import ProductCatalogAdapter
from services.product_retrieval_service import ProductRetrievalService, CatalogProductAgentPort, ProductRetrievalError


def intent(**updates):
    values = dict(raw_query='synthetic',effective_query='synthetic',categories=['手机'],confidence=1.,source='RULE')
    values.update(updates)
    return ValidatedUserIntent(**values)


def retrieval(): return ProductRetrievalService(ProductCatalogAdapter())


def test_phone_budget_and_inclusive_bounds():
    rows = retrieval().search_products(intent(price_min=2499,price_max=3999))
    assert rows and all(p.category == '手机' and 2499 <= p.price <= 3999 for p in rows)
    assert min(p.price for p in rows) == 2499 and max(p.price for p in rows) == 3999


def test_excluded_brand_and_positive_brand():
    rows = retrieval().search_products(intent(excluded_brands=['Apple'],price_max=5000))
    assert rows and all(p.brand.casefold() != 'apple' and p.price <= 5000 for p in rows)
    rows = retrieval().search_products(intent(brands=['apple']))
    assert rows and all(p.brand == 'Apple' for p in rows)


def test_multi_category_or():
    rows = retrieval().search_products(intent(categories=['手机','耳机']))
    assert len(rows) == 24 and {p.category for p in rows} == {'手机','耳机'}


def test_features_and_occasion_are_required_and_negatives_excluded():
    rows = retrieval().search_products(intent(positive_features=['拍照'],occasion='旅行',price_max=5000))
    assert rows and all({'拍照','旅行'} <= set(p.features) for p in rows)
    rows = retrieval().search_products(intent(negative_features=['长焦']))
    assert rows and all('长焦' not in p.features for p in rows)


def test_no_match_never_relaxes_constraints():
    assert retrieval().search_products(intent(price_max=1)) == []
    assert retrieval().search_products(intent(positive_features=['not-supported'])) == []


def test_catalog_search_delegates_same_filter_and_preserves_order():
    catalog = ProductCatalogAdapter()
    query = intent(price_max=5000,excluded_brands=['Apple'])
    assert catalog.search_products(query) == ProductRetrievalService(catalog).search_products(query)
    assert [p.id for p in catalog.search_products(query)] == [p.id for p in catalog.list_products()
        if p.category == '手机' and p.price <= 5000 and p.brand != 'Apple']


def test_clarification_and_invalid_intent_are_rejected():
    clarify = ClarificationResult(raw_query='synthetic',effective_query='synthetic',
        confidence=0.,source='RULE',reason='unknown_category',clarification_question='需要哪个品类？')
    with pytest.raises(ProductRetrievalError) as caught: retrieval().search_products(clarify)
    assert caught.value.code == 'CATALOG_NEEDS_CLARIFICATION'
    with pytest.raises(ProductRetrievalError): retrieval().search_products({})
    with pytest.raises(ProductRetrievalError):
        retrieval().search_products(intent().model_copy(update={'price_max':-1}))


def test_injected_product_port_no_reparse_or_stock_invention():
    query = intent(price_max=5000)
    reader = lambda: query
    port = CatalogProductAgentPort(retrieval(),reader)
    result = asyncio.run(port.run(query='synthetic',user_profile=None,num_items=3,strategy=None))
    assert result.success and all(p.product_id.startswith('phone') for p in result.products)
    assert all(p.stock == 0 and p.score == 0 for p in result.products)
    assert result.recall_strategy == 'local_catalog_file_order'
    with pytest.raises(ProductRetrievalError):
        asyncio.run(port.run(query='different',user_profile=None,num_items=3,strategy=None))
    with pytest.raises(ProductRetrievalError):
        asyncio.run(port.run(query='synthetic',user_profile=None,num_items=3,strategy='value'))


def catalog_workflow_api_service():
    """Test-only composition: local Catalog + controlled fake stock + old demo copy.

    This helper is also used by the disposable HTTP probe; it is NOT a production
    provider, and main.py/default mock dependencies remain untouched.
    """
    from scripts.run_workflow_demo import offline_dependencies
    from orchestrator.query_graph_executor import QueryGraphExecutor
    from services.query_workflow_service import QueryWorkflowService
    from services.workflow_api_service import WorkflowAPIService
    dependencies = offline_dependencies()
    catalog = ProductCatalogAdapter()
    product = CatalogProductAgentPort(ProductRetrievalService(catalog),lambda: dependencies['query_agent'].intent)
    class ControlledFakeInventory:
        async def run(self, *, products):
            # Explicit independent fixture facts, NOT derived from Catalog.stock.
            return InventoryResult(available_products=[p.product_id for p in products],
                stock_states={p.product_id:StockState(stock=5,status='confirmed_in_stock',source='database')
                              for p in products})
    graph = QueryGraphExecutor(mode='business',product_agent=product,
        inventory_agent=ControlledFakeInventory(),marketing_agent=dependencies['marketing_agent'])
    runtime = QueryWorkflowService(query_agent=dependencies['query_agent'],
        planner_agent=dependencies['planner_agent'],graph_executor=graph)
    return WorkflowAPIService(runtime)


@pytest.mark.parametrize('query,expected', [('旅行拍照手机，预算5000以内','success'),
    ('不要Apple，4000左右手机','success'), ('学生党笔记本，6000以内','success'),
    ('不要Apple，4000以内手机','success'), ('笔记本6000以内','success')])
def test_catalog_workflow_http_only_explicit_injection(query, expected):
    from routers.workflow_chat import create_workflow_chat_app
    response = TestClient(create_workflow_chat_app(catalog_workflow_api_service())).post(
        '/workflow/chat',json={'query':query})
    assert response.status_code == 200 and response.json()['status'] == expected
    if expected == 'success':
        products = response.json()['response']['products']
        assert products and all(not p['product_id'].startswith('DEMO_') for p in products)
        if query == '不要Apple，4000以内手机':
            assert all(p['brand'] != 'Apple' and p['price'] <= 4000 for p in products)
        if query == '笔记本6000以内':
            assert all(p['category'] == '笔记本' and p['price'] <= 6000 for p in products)


def test_local_services_never_access_network_storage_or_llm(monkeypatch):
    import sqlite3, socket, redis, redis.asyncio
    from langchain_openai import ChatOpenAI
    def denied(*args,**kwargs): pytest.fail('External service forbidden')
    async def denied_async(*args,**kwargs): pytest.fail('External service forbidden')
    with monkeypatch.context() as guard:
        guard.setattr(sqlite3,'connect',denied)
        guard.setattr(socket.socket,'connect',denied)
        guard.setattr(redis.Redis,'execute_command',denied)
        guard.setattr(redis.asyncio.Redis,'execute_command',denied_async)
        guard.setattr(ChatOpenAI,'ainvoke',denied_async)
        assert ProductCatalogAdapter().search_products(intent(price_max=5000))
