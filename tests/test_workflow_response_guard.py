"""Pure Guard checks plus Fake Workflow integration; never real business I/O."""
import asyncio
from copy import deepcopy

import pytest
from pydantic import ValidationError

from models.schemas import Product, StockState, PublicMarketingCopy
from models.workflow_response import WorkflowResponse
from models.workflow_response_guard import GuardViolation, ResponseGuardResult, ValidatedWorkflowResponse
from services.workflow_response_guard import WorkflowResponseGuard, ranked_candidate_scope, record_ranked_candidates


def product(**updates):
    return Product(product_id='A', name='合成手机', category='手机', price=3000., stock=2).model_copy(update=updates)


def response(**updates):
    value = WorkflowResponse(products=[product()], marketing=[PublicMarketingCopy(product_id='A',copy='合成测试文案')],
        inventory_status={'A':StockState(stock=2,status='degraded_in_stock',source='product_stock')})
    return value.model_copy(update=updates)


def guard(candidates=None, top_k=3):
    return WorkflowResponseGuard(ranked_candidates=[product()] if candidates is None else candidates, top_k=top_k)


def codes(result):
    assert not result.success and result.validated_response is None
    return {violation.code for violation in result.violations}


def test_normal_response_is_validated_copy():
    original = response()
    result = guard().validate(original)
    assert result.success and not result.violations and result.error_code is None
    assert result.validated_response.response == original
    assert result.validated_response.response is not original


def test_unknown_product_id():
    assert 'PRODUCT_NOT_IN_CANDIDATE' in codes(guard().validate(response(products=[product(product_id='UNKNOWN')])))


def test_price_modified():
    assert 'PRODUCT_PRICE_MISMATCH' in codes(guard().validate(response(products=[product(price=4000.)])))


def test_duplicate_product():
    assert 'PRODUCT_NOT_IN_CANDIDATE' in codes(guard().validate(response(products=[product(),product()])))


@pytest.mark.parametrize('updates', [{'name':''}, {'name':' '}, {'category':''},
    {'product_id':''}, {'price':-1.}, {'price':'3000'}, {'price':True}, {'price':float('nan')}])
def test_invalid_product_fields(updates):
    assert 'INVALID_PRODUCT_DATA' in codes(guard().validate(response(products=[product(**updates)])))


def test_missing_product_field():
    missing = Product.model_construct(product_id='A', category='手机', price=3000.)
    assert 'INVALID_PRODUCT_DATA' in codes(guard().validate(response(products=[missing])))


def test_out_of_stock_rejected():
    result = guard().validate(response(inventory_status={'A':StockState(stock=0,status='out_of_stock',source='database')}))
    assert 'OUT_OF_STOCK_PRODUCT' in codes(result)


@pytest.mark.parametrize('text', ['', ' ', '一定适合', '保证收益', '必然满意', '100%有效'])
def test_invalid_marketing(text):
    result = guard().validate(response(marketing=[{'product_id':'A','copy':text}]))
    assert 'INVALID_MARKETING_CONTENT' in codes(result)


def test_over_top_k():
    rows = [product(),product(product_id='B')]
    assert 'RESULT_LIMIT_EXCEEDED' in codes(guard(rows,top_k=1).validate(response(products=rows)))


def test_empty_response_success():
    value = WorkflowResponse()
    result = guard([]).validate(value)
    assert result.success and result.validated_response.response.products == []


@pytest.mark.parametrize('invalid', [None, {}, 'raw text', [], 123])
def test_agent_non_response_output(invalid):
    assert 'RESPONSE_SCHEMA_ERROR' in codes(guard().validate(invalid))


def test_nested_response_schema_error():
    assert 'RESPONSE_SCHEMA_ERROR' in codes(guard().validate(response(marketing=[])))
    assert 'RESPONSE_SCHEMA_ERROR' in codes(guard().validate(response(products='bad')))


def test_guard_does_not_modify_input_or_publish_raw_copy():
    original = response(marketing=[{'product_id':'A','copy':'一定PRIVATE_SENTINEL'}])
    before = deepcopy(original.__dict__)
    result = guard().validate(original)
    assert original.__dict__ == before
    assert 'PRIVATE_SENTINEL' not in result.model_dump_json()


def test_candidate_snapshot_is_immutable_independent_and_scoped():
    rows = [product()]
    with ranked_candidate_scope() as evidence:
        record_ranked_candidates(rows)
        rows[0].price = 4000.
        assert evidence.candidates[0].price == 3000.
        assert 'PRODUCT_PRICE_MISMATCH' in codes(guard(evidence.candidates).validate(response(products=rows)))
    with ranked_candidate_scope() as following:
        assert following.candidates is None


def test_invalid_candidate_evidence_fails_closed():
    assert 'CANDIDATE_EVIDENCE_INVALID' in codes(guard([product(price='bad')]).validate(response()))
    assert 'CANDIDATE_EVIDENCE_INVALID' in codes(guard([product(),product()]).validate(response()))


def test_strict_guard_models_and_consistency():
    with pytest.raises(ValidationError): GuardViolation(code='UNKNOWN',field='products')
    with pytest.raises(ValidationError): GuardViolation(code='INVALID_PRODUCT_DATA',field='products',extra='bad')
    with pytest.raises(ValidationError): ResponseGuardResult(success='true')
    with pytest.raises(ValidationError): ResponseGuardResult(success=True)
    with pytest.raises(ValidationError): ResponseGuardResult(success=False, error_code='INVALID_PRODUCT_DATA')
    with pytest.raises(ValidationError): ValidatedWorkflowResponse(response=WorkflowResponse(),extra=True)


def test_unknown_program_error_not_swallowed(monkeypatch):
    def broken(*args, **kwargs): raise RuntimeError('synthetic_program_bug')
    monkeypatch.setattr(WorkflowResponse,'model_validate',broken)
    with pytest.raises(RuntimeError): guard().validate(response())


def test_workflow_calls_guard_and_returns_explicit_error():
    from scripts.run_workflow_demo import offline_dependencies
    from orchestrator.query_graph_executor import QueryGraphExecutor
    from services.query_workflow_service import QueryWorkflowService, WorkflowError
    from models.workflow_request import WorkflowRequest
    from models.schemas import MarketingCopyResult
    class UnsafeMarketing:
        async def run(self, *, products, user_profile):
            return MarketingCopyResult(copies=[{'product_id':p.product_id,'copy':'一定满足'} for p in products])
    deps = offline_dependencies(mode='catalog')
    runtime = QueryWorkflowService(query_agent=deps['query_agent'],planner_agent=deps['planner_agent'],
        graph_executor=QueryGraphExecutor(mode='business',product_agent=deps['product_agent'],
            inventory_agent=deps['inventory_agent'],marketing_agent=UnsafeMarketing()))
    with pytest.raises(WorkflowError) as caught:
        asyncio.run(runtime.execute(WorkflowRequest(message='推荐手机')))
    assert caught.value.success is False and caught.value.code == 'WORKFLOW_RESPONSE_GUARD_FAILED'
    assert caught.value.cause_code == 'INVALID_MARKETING_CONTENT'
    assert caught.value.guard_result.violations


def test_http_fails_without_new_public_fields_and_trace_survives():
    from scripts.run_workflow_demo import offline_dependencies
    from orchestrator.query_graph_executor import QueryGraphExecutor
    from services.query_workflow_service import QueryWorkflowService
    from services.workflow_api_service import WorkflowAPIService
    from routers.workflow_chat import create_workflow_chat_app
    from fastapi.testclient import TestClient
    from models.schemas import MarketingCopyResult
    class UnsafeMarketing:
        async def run(self, *, products, user_profile):
            return MarketingCopyResult(copies=[{'product_id':p.product_id,'copy':'100%成功'} for p in products])
    deps = offline_dependencies()
    runtime = QueryWorkflowService(query_agent=deps['query_agent'],planner_agent=deps['planner_agent'],
        graph_executor=QueryGraphExecutor(mode='business',product_agent=deps['product_agent'],
            inventory_agent=deps['inventory_agent'],marketing_agent=UnsafeMarketing()))
    result = TestClient(create_workflow_chat_app(WorkflowAPIService(runtime))).post('/workflow/chat',json={'query':'推荐手机'})
    assert result.status_code == 503
    body = result.json()
    assert body['success'] is False and body['response'] is None
    assert body['error_code'] == 'WORKFLOW_ERROR' and body['trace']['status'] == 'failure'


def test_mock_success_and_valid_empty_workflow():
    from scripts.run_workflow_demo import offline_dependencies, run_demo
    for query in ('推荐手机', '手机预算0以内'):
        result = asyncio.run(run_demo(query, **offline_dependencies()))
        assert result['success']
    assert result['response']['products'] == []


def test_catalog_original_price_survives_tampered_graph_result():
    from scripts.run_workflow_demo import offline_dependencies
    from orchestrator.query_graph_executor import QueryGraphExecutor
    from services.query_workflow_service import QueryWorkflowService, WorkflowError
    from models.workflow_request import WorkflowRequest
    deps = offline_dependencies(mode='catalog')
    graph = QueryGraphExecutor(mode='business', product_agent=deps['product_agent'],
        inventory_agent=deps['inventory_agent'],marketing_agent=deps['marketing_agent'])
    class TamperedGraph:
        async def execute(self, plan, *, context):
            result = await graph.execute(plan,context=context)
            data = result.model_dump()
            data['results']['products']['products'][0]['price'] += 1
            return type(result).model_validate(data)
    service = QueryWorkflowService(query_agent=deps['query_agent'],planner_agent=deps['planner_agent'],graph_executor=TamperedGraph())
    with pytest.raises(WorkflowError) as caught:
        asyncio.run(service.execute(WorkflowRequest(message='推荐手机')))
    assert caught.value.code == 'WORKFLOW_RESPONSE_GUARD_FAILED'
    assert caught.value.cause_code == 'PRODUCT_PRICE_MISMATCH'


def test_concurrent_evidence_does_not_cross_requests():
    async def execute(pid):
        with ranked_candidate_scope() as evidence:
            record_ranked_candidates([product(product_id=pid)])
            await asyncio.sleep(0)
            return evidence.candidates[0].product_id
    async def concurrent():
        return await asyncio.gather(execute('A'),execute('B'))
    assert asyncio.run(concurrent()) == ['A','B']
