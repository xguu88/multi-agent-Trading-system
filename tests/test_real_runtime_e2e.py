import asyncio

from models.workflow_request import WorkflowRequest
from services.workflow_trace_collector import WorkflowTraceCollector
from tests.test_real_runtime_adapter import full_runtime


def test_full_e2e_real_modules_isolated_data(tmp_path, monkeypatch):
    async def run():
        async with full_runtime(tmp_path, monkeypatch) as (runtime, database, query, llm):
            collector = WorkflowTraceCollector()
            observed, scope = collector.instrument(runtime.workflow)
            runtime.workflow = observed
            with collector.capture(scope=scope) as capture:
                response, evidence = await runtime.execute_with_evidence(
                    WorkflowRequest(message='旅行拍照手机，预算5000以内', top_k=3))
                capture.finish('success')
                trace = capture.snapshot()
            assert trace.status == 'success' and trace.plan_steps
            assert response.products
            assert all(p.category == '手机' and p.price <= 5000 and '拍照' in p.tags for p in response.products)
            assert all(evidence['stages'][s] for s in ('QUERY','PLANNER','PLAN_GUARD',
                'PRODUCT_QUERY','RETRIEVAL','RANKING','PRODUCT','INVENTORY','MARKETING','RESPONSE_GUARD'))
            for product in response.products:
                row = await database.get_product(product.product_id)
                assert (product.price,product.brand,product.category,product.tags) == (row.price,row.brand,row.category,row.tags)
            assert query.calls == llm.calls == 1
    asyncio.run(run())
