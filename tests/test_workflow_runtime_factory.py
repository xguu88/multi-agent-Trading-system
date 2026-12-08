"""Mode selection with explicit Fake business interfaces, no real services."""
import asyncio

import pytest
from pydantic import ValidationError

from models.runtime_config import RuntimeConfig
from models.workflow_request import WorkflowRequest
from services.workflow_runtime_factory import WorkflowRuntimeFactory, WorkflowRuntimeError


def test_demo_mode_success():
    runtime = WorkflowRuntimeFactory().create(RuntimeConfig())
    response,evidence = asyncio.run(runtime.execute_with_evidence(WorkflowRequest(message='旅行拍照手机，预算5000以内')))
    assert response.products and evidence['stages']['RETRIEVAL']
    assert evidence['stages']['RANKING'] and evidence['stages']['PLAN_GUARD'] and evidence['stages']['RESPONSE_GUARD']
    assert all(p.price <= 5000 and p.category == '手机' for p in response.products)
    assert all(s.status == 'degraded_in_stock' for s in response.inventory_status.values())


def test_realistic_injection_success():
    from models.schemas import Product,MarketingCopyResult
    from models.tool_schemas import BatchStockResponse
    class Query:
        async def search_products(self,**kwargs):
            return [Product(product_id='external',name='合成商品',category='手机',brand='小米',price=3000.,
                tags=['拍照','旅行'],description='仅Fake业务数据')]
    class Inventory:
        async def get_batch_stock_details(self,ids):
            return BatchStockResponse(stocks={pid:7 for pid in ids},sources={pid:'database' for pid in ids})
    class Marketing:
        async def run(self,*,products,user_profile):
            return MarketingCopyResult(copies=[{'product_id':p.product_id,'copy':'合成文案'} for p in products])
    runtime = WorkflowRuntimeFactory().create(RuntimeConfig(mode='REALISTIC'),product_query=Query(),
        inventory_query=Inventory(),marketing_agent=Marketing())
    result = asyncio.run(runtime.execute(WorkflowRequest(message='旅行拍照手机5000以内')))
    assert result.products[0].product_id == 'external'
    assert result.products[0].stock == 0  # No DEMO stock overlay.
    assert result.inventory_status['external'].stock == 7


@pytest.mark.parametrize('deps', [{},{'product_query':object()},{'inventory_query':object()},{'marketing_agent':object()}])
def test_missing_dependency_fails(deps):
    with pytest.raises(WorkflowRuntimeError) as caught:
        WorkflowRuntimeFactory().create(RuntimeConfig(mode='REALISTIC'),**deps)
    assert caught.value.code == 'RUNTIME_DEPENDENCY_MISSING' and caught.value.stage == 'FACTORY'


def test_invalid_dependency_fails():
    with pytest.raises(WorkflowRuntimeError) as caught:
        WorkflowRuntimeFactory().create(RuntimeConfig(mode='REALISTIC'),product_query=object(),
            inventory_query=object(),marketing_agent=object())
    assert caught.value.code == 'RUNTIME_DEPENDENCY_INVALID'


@pytest.mark.parametrize('fields',[{'mode':'realistic'},{'mode':'INVALID'},{'enable_ranking':'true'},
    {'enable_plan_guard':1},{'extra':True},{'mode':'REALISTIC','enable_plan_guard':False},
    {'mode':'REALISTIC','enable_response_guard':False}])
def test_bad_config_rejected(fields):
    with pytest.raises(ValidationError): RuntimeConfig(**fields)


def test_demo_flags_have_effect_and_trace_preserves_flags():
    from services.workflow_trace_collector import WorkflowTraceCollector
    runtime = WorkflowRuntimeFactory().create(RuntimeConfig(enable_ranking=False,
        enable_response_guard=False,enable_plan_guard=False))
    response,evidence = asyncio.run(runtime.execute_with_evidence(WorkflowRequest(message='推荐手机')))
    assert response.products and all(p.score == 0 for p in response.products)
    assert not {'PLAN_GUARD','RESPONSE_GUARD','RANKING'} & evidence['stages'].keys()
    instrumented,_ = WorkflowTraceCollector().instrument(runtime.workflow)
    assert not instrumented.enable_plan_guard and not instrumented.enable_response_guard
    assert instrumented.execution_observer is runtime.workflow.execution_observer


def test_demo_rejects_real_dependency():
    with pytest.raises(WorkflowRuntimeError,match='DEMO_BUSINESS_DEPENDENCY_REJECTED'):
        WorkflowRuntimeFactory().create(RuntimeConfig(),marketing_agent=object())


def test_forged_config_revalidated():
    bad = RuntimeConfig.model_construct(mode='REALISTIC',enable_ranking=True,
        enable_response_guard=False,enable_plan_guard=False)
    with pytest.raises(WorkflowRuntimeError,match='RUNTIME_CONFIG_INVALID'):
        WorkflowRuntimeFactory().create(bad)
