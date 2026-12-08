"""Offline FULL Runtime: real modules, temporary SQLite and fake generation."""
import asyncio
import json
from contextlib import asynccontextmanager

import pytest
from langchain_core.messages import AIMessage

from models.database_models import ProductModel, InventoryModel
from models.schemas import InventoryResult, MarketingCopyResult, StockState, Product
from models.runtime_config import RuntimeConfig
from models.tool_schemas import BatchStockResponse
from services.database import DatabaseService
from services.product_catalog_adapter import ProductCatalogAdapter
from services.real_inventory_adapter import RealInventoryAdapter
from services.real_marketing_adapter import RealMarketingAdapter
from services.workflow_runtime_factory import WorkflowRuntimeFactory, WorkflowRuntimeError
from models.workflow_request import WorkflowRequest


@asynccontextmanager
async def full_runtime(tmp_path, monkeypatch, *, failure=None):
    database = DatabaseService('sqlite+aiosqlite:///' + str(tmp_path / 'isolated.sqlite').replace('\\', '/'))
    await database.create_tables()
    async with database.session_factory() as session:
        for product in ProductCatalogAdapter().list_products():
            session.add(ProductModel(product_id=product.id, name=product.name, category=product.category,
                brand=product.brand, price=product.price, tags=product.features, description=product.description))
            session.add(InventoryModel(product_id=product.id, stock=7))
        await session.commit()
    class InventoryQuery:
        calls = 0
        async def get_batch_stock_details(self, ids):
            self.calls += 1
            if failure == 'inventory':
                return None  # Must not resurrect the metadata stock snapshot.
            rows = [await database.get_inventory(pid) for pid in ids]
            return BatchStockResponse(stocks={r.product_id:r.stock for r in rows},
                                      sources={r.product_id:'database' for r in rows})
    query = InventoryQuery()
    from agents.inventory_agent import InventoryAgent
    inventory = InventoryAgent(inventory_query_service=query)
    class LLM:
        calls = 0
    # Use copies only for the final IDs, as the real Marketing Agent requires.
    llm = LLM()
    from agents import marketing_copy_agent as module
    monkeypatch.setattr(module, 'ChatOpenAI', lambda **kwargs:llm)
    marketing = module.MarketingCopyAgent()
    original_execute = marketing._execute
    class ScopedLLM:
        async def ainvoke(self, messages):
            llm.calls += 1
            if failure == 'marketing': raise ConnectionError('synthetic_unavailable')
            return AIMessage(content=json.dumps([{'product_id':pid,
                'copy':'一定' if failure == 'guard' else '合成测试文案'} for pid in final_ids]))
    final_ids = []
    marketing.llm = ScopedLLM()
    async def execute(**kwargs):
        final_ids[:] = [p.product_id for p in kwargs['products']]
        return await original_execute(**kwargs)
    monkeypatch.setattr(marketing, '_execute', execute)
    if failure == 'product':
        async def unavailable(): raise ConnectionError('synthetic_database_failure')
        monkeypatch.setattr(database, 'get_all_products', unavailable)
    runtime = WorkflowRuntimeFactory().create(RuntimeConfig(mode='REALISTIC_FULL'),
        product_query=database, inventory_agent=inventory, marketing_agent=marketing)
    try:
        yield runtime, database, query, llm
    finally:
        await database.close()


@pytest.mark.parametrize('missing', ['product_query','inventory_agent','marketing_agent'])
def test_missing_dependency_no_fallback(missing):
    args = dict(product_query=object(), inventory_agent=object(), marketing_agent=object())
    args[missing] = None
    with pytest.raises(WorkflowRuntimeError) as caught:
        WorkflowRuntimeFactory().create(RuntimeConfig(mode='REALISTIC_FULL'), **args)
    assert caught.value.stage == 'FACTORY' and caught.value.cause_code


def test_fallback_capable_product_query_rejected():
    class Query:
        async def search_products(self, **kwargs): return []
    with pytest.raises(WorkflowRuntimeError) as caught:
        WorkflowRuntimeFactory().create(RuntimeConfig(mode='REALISTIC_FULL'), product_query=Query(),
            inventory_agent=object(), marketing_agent=object())
    assert caught.value.code == 'PRODUCT_DEPENDENCY_INVALID'


@pytest.mark.parametrize('failure,code,stage', [('product','PRODUCT_QUERY_FAILED','PRODUCT'),
    ('inventory','INVENTORY_UNAVAILABLE','INVENTORY'),('marketing','MARKETING_UNAVAILABLE','MARKETING'),
    ('guard','WORKFLOW_RESPONSE_GUARD_FAILED','RESPONSE')])
def test_full_dependency_failures(tmp_path, monkeypatch, failure, code, stage):
    async def run():
        async with full_runtime(tmp_path, monkeypatch, failure=failure) as (runtime,*_):
            with pytest.raises(WorkflowRuntimeError) as caught:
                await runtime.execute(WorkflowRequest(message='旅行拍照手机，预算5000以内'))
            assert caught.value.stage == stage
            assert caught.value.code == code
            assert caught.value.cause_code
    asyncio.run(run())


@pytest.mark.parametrize('adapter,result', [(RealInventoryAdapter, InventoryResult(success=False)),
    (RealMarketingAdapter, MarketingCopyResult(success=False))])
def test_agent_failed_results_rejected(adapter, result):
    class Agent:
        async def run(self, **kwargs): return result
    with pytest.raises(WorkflowRuntimeError): asyncio.run(adapter(Agent()).run(products=[]))


def test_full_guards_cannot_disable():
    from pydantic import ValidationError
    with pytest.raises(ValidationError): RuntimeConfig(mode='REALISTIC_FULL', enable_response_guard=False)


@pytest.mark.parametrize('source,stock,status', [('unknown',None,'unknown'),
    ('product_stock',7,'degraded_in_stock'),('mcp_unspecified',7,'degraded_in_stock')])
def test_unknown_and_snapshot_stock_are_unavailable(source, stock, status):
    class Agent:
        async def run(self, **kwargs):
            return InventoryResult(stock_states={'test':StockState(source=source,stock=stock,status=status)})
    with pytest.raises(WorkflowRuntimeError) as caught:
        asyncio.run(RealInventoryAdapter(Agent()).run(products=[Product(product_id='test',
            name='synthetic',price=1,category='手机')]))
    assert caught.value.code == 'INVENTORY_UNAVAILABLE'


def test_real_zero_stock_is_not_unavailable():
    class Agent:
        async def run(self, **kwargs):
            return InventoryResult(stock_states={'test':StockState(source='database',stock=0,status='out_of_stock')})
    result = asyncio.run(RealInventoryAdapter(Agent()).run(products=[Product(product_id='test',
        name='synthetic',price=1,category='手机')]))
    assert result.stock_states['test'].stock == 0 and result.available_products == []


@pytest.mark.parametrize('config', [RuntimeConfig(),RuntimeConfig(mode='REALISTIC')])
def test_inventory_agent_not_silently_ignored_by_older_modes(config):
    with pytest.raises(WorkflowRuntimeError):
        WorkflowRuntimeFactory().create(config, inventory_agent=object())


def test_empty_database_is_empty_not_demo(tmp_path, monkeypatch):
    async def run():
        async with full_runtime(tmp_path, monkeypatch) as (runtime, database, query, llm):
            async def empty(): return []
            monkeypatch.setattr(database, 'get_all_products', empty)
            response = await runtime.execute(WorkflowRequest(message='推荐手机'))
            assert response.products == [] and llm.calls == 0
    asyncio.run(run())


def test_metadata_snapshot_not_reused_between_requests(tmp_path, monkeypatch):
    async def run():
        async with full_runtime(tmp_path, monkeypatch) as (runtime, database,*_):
            original = database.get_all_products
            calls = []
            async def read():
                calls.append(1)
                return await original()
            monkeypatch.setattr(database, 'get_all_products', read)
            request = WorkflowRequest(message='推荐手机和耳机')
            await runtime.execute(request)
            await runtime.execute(request)
            assert len(calls) == 2
    asyncio.run(run())
