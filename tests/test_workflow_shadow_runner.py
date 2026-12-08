"""Observation only: synthetic snapshots/Fake read-only ports, no business writes."""
import asyncio
import ast
from pathlib import Path

import pytest
from pydantic import ValidationError

from models.schemas import (Product, RecommendationResponse, InventoryResult, StockState,
    AgentResult, UserProfile, ProductRecResult, MarketingCopyResult)
from models.memory_schemas import StrategyStatus
from models.workflow_request import WorkflowRequest
from models.workflow_response import WorkflowResponse
from models.workflow_execution_context import WorkflowExecutionContext
from models.workflow_shadow_result import WorkflowShadowResult
from services.workflow_shadow_runner import (WorkflowShadowRunner, SupervisorResponseReplay,
    WorkflowResponseReplay, ShadowInputError)


def request():
    return WorkflowRequest(message='拍照手机，预算5000以内',user_id='synthetic',top_k=3)


def responses(pid='A', strategy='value', quantity=2, source='database'):
    product = Product(product_id=pid,name='Synthetic',category='手机',price=3000,stock=quantity,score=12)
    state = StockState(stock=quantity,status='confirmed_in_stock',source=source)
    copies = [{'product_id':pid,'copy':'Synthetic copy'}]
    old = RecommendationResponse(request_id='synthetic-old',user_id='synthetic',products=[product],
        marketing_copies=copies,total_latency_ms=100,
        experiment=StrategyStatus(strategy=strategy),
        agent_results={'inventory':InventoryResult(available_products=[pid],stock_states={pid:state})})
    new = WorkflowResponse(products=[product],marketing=copies,strategy=strategy,
        inventory_status={pid:state},context=WorkflowExecutionContext(strategy=strategy))
    return old,new


class OldPort:
    def __init__(self, result): self.result,self.calls = result,[]
    async def recommend_shadow(self, req):
        self.calls.append(req)
        if isinstance(self.result,BaseException): raise self.result
        return self.result


class NewPort:
    def __init__(self, result): self.result,self.calls = result,[]
    async def execute_shadow(self, req):
        self.calls.append(req)
        if isinstance(self.result,BaseException): raise self.result
        return self.result


def compare(old,new,**options):
    return asyncio.run(WorkflowShadowRunner(old_supervisor=OldPort(old),
        new_workflow=NewPort(new),**options).compare(request()))


def test_equal_results_have_all_metrics_match():
    result = compare(*responses())
    assert isinstance(result,WorkflowShadowResult) and result.comparison.outcome == 'MATCH'
    flags = result.comparison
    assert flags.product_ids_match and flags.product_count_match and flags.strategy_match
    assert flags.inventory_match and flags.marketing_empty_match
    assert not flags.mismatch_reasons
    assert result.old_result.result.reported_latency_ms == 100


def test_different_product_ids_are_visible():
    old,_ = responses('A')
    _,new = responses('B')
    result = compare(old,new)
    assert result.comparison.outcome == 'MISMATCH' and not result.comparison.product_ids_match
    assert result.comparison.product_count_match


def test_different_product_count():
    old,new = responses()
    new = WorkflowResponse(strategy='value',context=WorkflowExecutionContext(strategy='value'))
    result = compare(old,new)
    assert result.comparison.outcome == 'MISMATCH' and not result.comparison.product_count_match


def test_strategy_is_not_inferred_from_group_name():
    old,new = responses()
    old = old.model_copy(update={'experiment':None,'experiment_group':'control'})
    result = compare(old,new)
    assert result.comparison.strategy_match is None
    assert result.comparison.outcome == 'INCONCLUSIVE'
    assert 'strategy_match' in result.comparison.unavailable_metrics


def test_different_strategy():
    old,_ = responses(strategy='value')
    _,new = responses(strategy='relevance')
    result = compare(old,new)
    assert result.comparison.outcome == 'MISMATCH' and not result.comparison.strategy_match


def test_stock_quantity_and_source_differences_are_visible():
    old,_ = responses(quantity=2)
    _,new = responses(quantity=3,source='redis')
    result = compare(old,new)
    assert not result.comparison.inventory_match


def test_missing_inventory_evidence_is_unknown_not_match():
    old,new = responses()
    old = old.model_copy(update={'agent_results':{}})
    result = compare(old,new)
    assert result.old_result.result.inventory_status['A'].status == 'unknown'
    assert result.comparison.inventory_match is None
    assert result.comparison.outcome == 'INCONCLUSIVE'


def test_marketing_emptiness_comparison():
    old,new = responses()
    old = old.model_copy(update={'marketing_copies':[]})
    assert not compare(old,new).comparison.marketing_empty_match


@pytest.mark.parametrize('fail_old,fail_new,outcome', [(True,False,'OLD_FAILED'),
    (False,True,'NEW_FAILED'),(True,True,'BOTH_FAILED')])
def test_failures_are_independent_and_do_not_produce_fake_empty_success(fail_old,fail_new,outcome):
    old,new = responses()
    a = OldPort(RuntimeError('PRIVATE_FAILURE_SENTINEL') if fail_old else old)
    b = NewPort(RuntimeError('PRIVATE_FAILURE_SENTINEL') if fail_new else new)
    result = asyncio.run(WorkflowShadowRunner(old_supervisor=a,new_workflow=b).compare(request()))
    assert result.comparison.outcome == outcome and len(a.calls) == len(b.calls) == 1
    assert result.old_result.status == ('OLD_FAILED' if fail_old else 'SUCCESS')
    assert result.new_result.status == ('NEW_FAILED' if fail_new else 'SUCCESS')
    assert 'PRIVATE_FAILURE_SENTINEL' not in result.model_dump_json()
    assert result.latency.new_minus_old_ms is None


def test_partial_old_agent_failure_is_not_reported_as_success():
    old,new = responses()
    old = old.model_copy(update={'agent_results':{'product_rec':AgentResult(agent_name='product_rec',success=False)}})
    result = compare(old,new)
    assert result.old_result.status == 'OLD_FAILED'
    assert result.old_result.error_code == 'SHADOW_OLD_AGENT_FAILED'


def test_monotonic_port_latency_not_original_pipeline_latency():
    # total start; old start/end; new start/end; comparison start/end.
    times = iter([0.0,0.001,0.011,0.012,0.032,0.034,0.035])
    result = compare(*responses(),clock=lambda:next(times))
    assert result.latency.old_ms == pytest.approx(10)
    assert result.latency.new_ms == pytest.approx(20)
    assert result.latency.total_ms == pytest.approx(35)
    assert result.latency.comparison_ms == pytest.approx(1)
    assert result.latency.new_minus_old_ms == pytest.approx(10)
    assert result.old_result.result.reported_latency_ms == 100


def test_normal_production_endpoints_are_never_called():
    class UnsafeOld:
        async def recommend(self,req): pytest.fail('Production Memory/Exposure write path called')
    class UnsafeNew:
        async def execute(self,req): pytest.fail('Unreviewed runtime dependencies called')
    result = asyncio.run(WorkflowShadowRunner(old_supervisor=UnsafeOld(),new_workflow=UnsafeNew()).compare(request()))
    assert result.comparison.outcome == 'BOTH_FAILED'
    assert result.old_result.error_code == result.new_result.error_code == 'SHADOW_READ_ONLY_PORT_REQUIRED'
    assert not result.old_result.executed and not result.new_result.executed


def test_snapshot_replay_needs_no_supervisor_or_workflow_execution():
    old,new = responses()
    result = asyncio.run(WorkflowShadowRunner(old_supervisor=SupervisorResponseReplay(request(),old),
        new_workflow=WorkflowResponseReplay(request(),new)).compare(request()))
    assert result.comparison.outcome == 'MATCH'
    assert result.old_result.source == result.new_result.source == 'snapshot_replay'


def test_replay_cannot_use_a_snapshot_for_another_request():
    old,new = responses()
    runner = WorkflowShadowRunner(old_supervisor=SupervisorResponseReplay(request(),old),
                                  new_workflow=WorkflowResponseReplay(request(),new))
    result = asyncio.run(runner.compare(WorkflowRequest(message='推荐耳机',user_id='synthetic')))
    assert result.comparison.outcome == 'BOTH_FAILED'
    assert result.old_result.error_code == 'SHADOW_REPLAY_REQUEST_MISMATCH'


def test_replay_user_mismatch_is_rejected():
    old,_ = responses()
    with pytest.raises(ShadowInputError):
        SupervisorResponseReplay(WorkflowRequest(message='推荐手机',user_id='other-synthetic'),old)


def test_raw_context_user_history_and_user_id_are_not_saved_in_evidence():
    old,new = responses()
    new = new.model_copy(update={'context':WorkflowExecutionContext(strategy='value',
        user_profile=UserProfile(user_id='PRIVATE_ID_SENTINEL',recent_views=['PRIVATE_HISTORY_SENTINEL']))})
    result = compare(old,new)
    evidence = result.model_dump_json()
    assert 'PRIVATE_HISTORY_SENTINEL' not in evidence and 'PRIVATE_ID_SENTINEL' not in evidence
    assert 'user_profile' not in evidence and 'context' not in evidence
    assert request().message not in evidence


def test_captured_responses_are_not_mutated_by_runner():
    old,new = responses()
    before = old.model_dump_json(),new.model_dump_json()
    compare(old,new)
    assert before == (old.model_dump_json(),new.model_dump_json())


def test_one_branch_failure_does_not_cancel_peer_without_random_sleep():
    async def run():
        started_old,started_new,release = asyncio.Event(),asyncio.Event(),asyncio.Event()
        old,new = responses()
        class A:
            async def recommend_shadow(self,req):
                started_old.set()
                await started_new.wait()
                raise RuntimeError('Synthetic old failure')
        class B:
            async def execute_shadow(self,req):
                started_new.set()
                await release.wait()
                return new
        task = asyncio.create_task(WorkflowShadowRunner(old_supervisor=A(),new_workflow=B()).compare(request()))
        await started_old.wait()
        await started_new.wait()
        release.set()
        return await task
    result = asyncio.run(run())
    assert result.comparison.outcome == 'OLD_FAILED' and result.new_result.status == 'SUCCESS'


def test_cancellation_propagates_and_cleans_up_other_branch():
    async def run():
        started,cleaned = asyncio.Event(),asyncio.Event()
        class A:
            async def recommend_shadow(self,req):
                await started.wait()
                raise asyncio.CancelledError()
        class B:
            async def execute_shadow(self,req):
                started.set()
                try: await asyncio.Event().wait()
                finally: cleaned.set()
        with pytest.raises(asyncio.CancelledError):
            await WorkflowShadowRunner(old_supervisor=A(),new_workflow=B()).compare(request())
        assert cleaned.is_set()
    asyncio.run(run())


def test_empty_results_can_match_without_fabricating_stock():
    old = RecommendationResponse(request_id='empty',user_id='synthetic',experiment=StrategyStatus(strategy='value'))
    new = WorkflowResponse(strategy='value',context=WorkflowExecutionContext(strategy='value'))
    assert compare(old,new).comparison.outcome == 'MATCH'


@pytest.mark.parametrize('side', ['old','new'])
def test_invalid_branch_response_is_explicit_failure(side):
    old,new = responses()
    result = compare({} if side == 'old' else old, {} if side == 'new' else new)
    assert result.comparison.outcome == ('OLD_FAILED' if side == 'old' else 'NEW_FAILED')


def test_summary_roundtrip_and_strict_schema():
    result = compare(*responses())
    assert WorkflowShadowResult.model_validate_json(result.model_dump_json()) == result
    with pytest.raises(ValidationError):
        WorkflowShadowResult.model_validate({**result.model_dump(),'raw_context':{}})


def test_imports_do_not_create_supervisor_agents_or_persistence_clients():
    tree = ast.parse(Path('services/workflow_shadow_runner.py').read_text(encoding='utf-8'))
    forbidden = ('agents','orchestrator','redis','sqlalchemy','services.memory','services.order','services.mcp')
    assert not any(isinstance(n,ast.ImportFrom) and n.module and n.module.startswith(forbidden) for n in ast.walk(tree))
    assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in
        {'SupervisorOrchestrator','QueryWorkflowService','MemoryStore','OrderService'} for n in ast.walk(tree))


def test_replay_under_real_storage_network_and_write_guards(monkeypatch):
    import socket,sqlite3,redis,redis.asyncio
    from services.memory_store import MemoryStore
    def denied(*args,**kwargs): pytest.fail('Real side effect attempted')
    async def denied_async(*args,**kwargs): pytest.fail('Real side effect attempted')
    old,new = responses()
    async def run():
        with monkeypatch.context() as guard:
            guard.setattr(socket.socket,'connect',denied)
            guard.setattr(sqlite3,'connect',denied)
            guard.setattr(redis.Redis,'execute_command',denied)
            guard.setattr(redis.asyncio.Redis,'execute_command',denied_async)
            guard.setattr(MemoryStore,'save_session',denied_async)
            return await WorkflowShadowRunner(old_supervisor=SupervisorResponseReplay(request(),old),
                new_workflow=WorkflowResponseReplay(request(),new)).compare(request())
    assert asyncio.run(run()).comparison.outcome == 'MATCH'


def test_reviewed_fake_shadow_port_can_invoke_actual_runtime_with_only_fake_business_agents():
    from agents.user_query_agent import UserQueryAgent
    from agents.planner_agent import PlannerAgent
    from orchestrator.query_graph_executor import QueryGraphExecutor
    from services.query_workflow_service import QueryWorkflowService
    class FakeAgent:
        def __init__(self,result): self.result=result
        async def run(self,**kwargs): return self.result
    old,new = responses()
    product = old.products[0]
    graph = QueryGraphExecutor(product_agent=FakeAgent(ProductRecResult(products=[product])),
        inventory_agent=FakeAgent(InventoryResult(available_products=['A'],stock_states=new.inventory_status)),
        marketing_agent=FakeAgent(MarketingCopyResult(copies=old.marketing_copies)),mode='business')
    class Experiment:
        async def resolve_strategy(self,state): return 'value'  # no assignments/learning/writes
    runtime = QueryWorkflowService(query_agent=UserQueryAgent(),planner_agent=PlannerAgent(),
        graph_executor=graph,experiment_resolver=Experiment())
    class ReviewedFakePort:
        async def execute_shadow(self,req): return await runtime.execute(req)
    result = asyncio.run(WorkflowShadowRunner(old_supervisor=SupervisorResponseReplay(request(),old),
        new_workflow=ReviewedFakePort()).compare(request()))
    assert result.comparison.outcome == 'MATCH' and result.new_result.source == 'read_only_port'
