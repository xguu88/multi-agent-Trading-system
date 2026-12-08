"""Production-shaped captures only: injected replay/Fake ports, no production traffic."""
import asyncio
import ast
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from models.schemas import (Product, RecommendationResponse, InventoryResult, StockState, UserProfile)
from models.memory_schemas import StrategyStatus
from models.workflow_response import WorkflowResponse
from models.workflow_execution_context import WorkflowExecutionContext
from models.workflow_mirror_request import WorkflowMirrorRequest
from models.workflow_shadow_result import WorkflowShadowResult
from services.workflow_shadow_runner import WorkflowShadowRunner
from services.workflow_mirror_runtime import (WorkflowMirrorRuntime, MirrorError,
    LegacyReadAdapter, WorkflowReadAdapter, SnapshotShadowRunnerFactory)


def request(**changes):
    data = dict(request_id='mirror-001',user_id='synthetic',scene='search',
        query='拍照手机，预算5000以内',top_k=3,timestamp=datetime(2026,10,12,tzinfo=timezone.utc))
    data.update(changes)
    return WorkflowMirrorRequest(**data)


def responses(pid='A', user='synthetic'):
    product = Product(product_id=pid,name='Synthetic',category='手机',price=3000,stock=2)
    state = StockState(stock=2,status='confirmed_in_stock',source='database')
    old = RecommendationResponse(request_id='old-capture',user_id=user,products=[product],
        marketing_copies=[{'product_id':pid,'copy':'Synthetic'}],experiment=StrategyStatus(strategy='value'),
        agent_results={'inventory':InventoryResult(available_products=[pid],stock_states={pid:state})})
    new = WorkflowResponse(products=[product],marketing=[{'product_id':pid,'copy':'Synthetic'}],
        strategy='value',inventory_status={pid:state},context=WorkflowExecutionContext(strategy='value'))
    return old,new


class ReadPort:
    def __init__(self, result): self.result,self.calls = result,[]
    async def read_snapshot(self, req):
        self.calls.append(req)
        if isinstance(self.result,BaseException): raise self.result
        return self.result


def factory():
    return SnapshotShadowRunnerFactory(runner_builder=WorkflowShadowRunner)


def runtime(old=None,new=None,shadow_factory=None):
    a,b = responses()
    legacy = ReadPort(a if old is None else old)
    workflow = ReadPort(b if new is None else new)
    return WorkflowMirrorRuntime(legacy_read_adapter=legacy,workflow_read_adapter=workflow,
        shadow_runner_factory=shadow_factory or factory()),legacy,workflow


def test_normal_mirror_uses_captured_read_adapters_and_preserves_request_id():
    req = request()
    old,new = responses()
    mirror = WorkflowMirrorRuntime(legacy_read_adapter=LegacyReadAdapter(req,old),
        workflow_read_adapter=WorkflowReadAdapter(req,new),shadow_runner_factory=factory())
    result = asyncio.run(mirror.mirror(req))
    assert isinstance(result,WorkflowShadowResult)
    assert result.request_id == req.request_id and result.comparison.outcome == 'MATCH'
    assert result.old_result.source == result.new_result.source == 'snapshot_replay'


def test_all_six_parameters_reach_both_read_adapters_unchanged():
    mirror,legacy,workflow = runtime()
    req = request(query='推荐手机',top_k=2)
    asyncio.run(mirror.mirror(req))
    assert legacy.calls[0].model_dump() == workflow.calls[0].model_dump() == req.model_dump()
    assert legacy.calls[0] is not workflow.calls[0] and legacy.calls[0] is not req


def test_factory_receives_correct_common_request_and_snapshots_once():
    calls = []
    class RecordingFactory:
        def bind(self,req,**kwargs):
            calls.append((req,kwargs))
            return factory().bind(req,**kwargs)
    mirror,legacy,workflow = runtime(shadow_factory=RecordingFactory())
    result = asyncio.run(mirror.mirror(request()))
    req,frames = calls[0]
    assert len(calls) == len(legacy.calls) == len(workflow.calls) == 1
    assert req.message == request().query and req.user_id == request().user_id
    assert req.scene == request().scene and req.top_k == request().top_k
    assert frames['legacy'].response.user_id == 'synthetic'
    assert frames['workflow'].response.products[0].product_id == 'A'
    assert result.request_id == request().request_id


@pytest.mark.parametrize('old_failed,new_failed,codes', [(True,False,('LEGACY_FAILED',)),
    (False,True,('WORKFLOW_FAILED',)),(True,True,('LEGACY_FAILED','WORKFLOW_FAILED'))])
def test_read_failures_do_not_cancel_other_adapter_and_keep_comparison_evidence(old_failed,new_failed,codes):
    old,new = responses()
    root = RuntimeError('PRIVATE_READ_SENTINEL')
    mirror,legacy,workflow = runtime(old=root if old_failed else old,new=root if new_failed else new)
    with pytest.raises(MirrorError) as caught: asyncio.run(mirror.mirror(request()))
    error = caught.value
    assert error.success is False and error.failure_codes == codes and error.code == codes[0]
    assert len(legacy.calls) == len(workflow.calls) == 1
    assert error.__cause__ is root
    assert error.shadow_result.request_id == request().request_id
    assert error.shadow_result.comparison.outcome == ('BOTH_FAILED' if len(codes) == 2 else
        'OLD_FAILED' if old_failed else 'NEW_FAILED')
    assert 'PRIVATE_READ_SENTINEL' not in str(error) + error.shadow_result.model_dump_json()


def test_different_products_are_observed_not_failed_or_rolled_back():
    old,_ = responses('A')
    _,new = responses('B')
    mirror,*_ = runtime(old=old,new=new)
    result = asyncio.run(mirror.mirror(request()))
    assert result.comparison.outcome == 'MISMATCH' and not result.comparison.product_ids_match


def test_shadow_failure_keeps_explicit_code_and_original_cause():
    root = RuntimeError('PRIVATE_SHADOW_SENTINEL')
    class BrokenRunner:
        async def compare(self,req): raise root
    class Binder:
        def bind(self,*args,**kwargs): return BrokenRunner()
    mirror,legacy,workflow = runtime(shadow_factory=Binder())
    with pytest.raises(MirrorError) as caught: asyncio.run(mirror.mirror(request()))
    assert caught.value.code == 'SHADOW_FAILED' and caught.value.__cause__ is root
    assert caught.value.shadow_result is None and 'PRIVATE_SHADOW_SENTINEL' not in str(caught.value)
    assert len(legacy.calls) == len(workflow.calls) == 1


def test_binding_failure_keeps_read_failure_codes():
    class BrokenFactory:
        def bind(self,*args,**kwargs): raise ValueError('Synthetic bind failure')
    mirror,*_ = runtime(old=RuntimeError('Synthetic old failure'),shadow_factory=BrokenFactory())
    with pytest.raises(MirrorError) as caught: asyncio.run(mirror.mirror(request()))
    assert caught.value.code == 'SHADOW_FAILED'
    assert caught.value.failure_codes == ('LEGACY_FAILED','SHADOW_FAILED')


def test_bad_shadow_result_is_not_reported_as_success():
    class BadRunner:
        async def compare(self,req): return {}
    class Binder:
        def bind(self,*args,**kwargs): return BadRunner()
    mirror,*_ = runtime(shadow_factory=Binder())
    with pytest.raises(MirrorError) as caught: asyncio.run(mirror.mirror(request()))
    assert caught.value.code == 'SHADOW_FAILED'


def test_unsafe_normal_endpoints_are_never_used():
    class Legacy:
        async def recommend(self,req): pytest.fail('Normal Supervisor invoked')
    class Workflow:
        async def execute(self,req): pytest.fail('Normal Workflow invoked')
    mirror = WorkflowMirrorRuntime(legacy_read_adapter=Legacy(),workflow_read_adapter=Workflow(),
                                  shadow_runner_factory=factory())
    with pytest.raises(MirrorError) as caught: asyncio.run(mirror.mirror(request()))
    assert caught.value.failure_codes == ('LEGACY_FAILED','WORKFLOW_FAILED')


def test_user_mismatch_is_rejected_before_comparing_private_snapshot():
    old,new = responses(user='other-synthetic')
    mirror,*_ = runtime(old=old,new=new)
    with pytest.raises(MirrorError) as caught: asyncio.run(mirror.mirror(request()))
    assert caught.value.code == 'LEGACY_FAILED'


def test_wrong_new_profile_is_rejected():
    old,new = responses()
    new = new.model_copy(update={'context':WorkflowExecutionContext(strategy='value',
        user_profile=UserProfile(user_id='other-synthetic'))})
    mirror,*_ = runtime(old=old,new=new)
    with pytest.raises(MirrorError) as caught: asyncio.run(mirror.mirror(request()))
    assert caught.value.code == 'WORKFLOW_FAILED'


@pytest.mark.parametrize('homepage,query', [(True,''),(True,'homepage'),(False,'推荐手机')])
def test_homepage_and_search_mapping(homepage,query):
    mirror,legacy,workflow = runtime()
    req = request(scene='homepage' if homepage else 'search',query=query)
    assert asyncio.run(mirror.mirror(req)).comparison.outcome == 'MATCH'
    assert legacy.calls[0].query == workflow.calls[0].query == query


@pytest.mark.parametrize('changes', [{'query':'a'*2001},{'query':' '},{'top_k':0},
    {'top_k':21},{'top_k':True},{'request_id':' '},{'user_id':' '},
    {'timestamp':datetime(2026,10,12)},{'extra':True}])
def test_mirror_request_validation(changes):
    with pytest.raises(ValidationError): request(**changes)


def test_invalid_constructed_request_does_not_call_any_component():
    mirror,legacy,workflow = runtime()
    bad = request().model_copy(update={'top_k':0})
    with pytest.raises(MirrorError) as caught: asyncio.run(mirror.mirror(bad))
    assert caught.value.code == 'MIRROR_REQUEST_INVALID'
    assert not legacy.calls and not workflow.calls


def test_mirror_schema_roundtrip_and_full_legal_query_preserved():
    req = request(query='x'*1990+'5000以内手机')
    assert WorkflowMirrorRequest.model_validate_json(req.model_dump_json()) == req
    mirror,legacy,_ = runtime()
    asyncio.run(mirror.mirror(req))
    assert legacy.calls[0].query == req.query


def test_read_failure_does_not_cancel_peer_deterministic_events():
    async def run():
        started,release = asyncio.Event(),asyncio.Event()
        _,new = responses()
        class Legacy:
            async def read_snapshot(self,req):
                await started.wait()
                raise RuntimeError('Synthetic legacy failure')
        class Workflow:
            async def read_snapshot(self,req):
                started.set()
                await release.wait()
                return new
        mirror = WorkflowMirrorRuntime(legacy_read_adapter=Legacy(),workflow_read_adapter=Workflow(),
                                      shadow_runner_factory=factory())
        task = asyncio.create_task(mirror.mirror(request()))
        await started.wait()
        release.set()
        with pytest.raises(MirrorError) as caught: await task
        return caught.value
    error = asyncio.run(run())
    assert error.shadow_result.new_result.status == 'SUCCESS'


def test_cancelled_adapter_cancels_peer_and_propagates():
    async def run():
        started,cleaned = asyncio.Event(),asyncio.Event()
        class Legacy:
            async def read_snapshot(self,req):
                await started.wait()
                raise asyncio.CancelledError()
        class Workflow:
            async def read_snapshot(self,req):
                started.set()
                try: await asyncio.Event().wait()
                finally: cleaned.set()
        mirror = WorkflowMirrorRuntime(legacy_read_adapter=Legacy(),workflow_read_adapter=Workflow(),
                                      shadow_runner_factory=factory())
        with pytest.raises(asyncio.CancelledError): await mirror.mirror(request())
        assert cleaned.is_set()
    asyncio.run(run())


def test_concurrent_mirrors_have_independent_request_binding():
    class Legacy:
        async def read_snapshot(self,req): return responses(req.request_id,user=req.user_id)[0]
    class Workflow:
        async def read_snapshot(self,req): return responses(req.request_id,user=req.user_id)[1]
    mirror = WorkflowMirrorRuntime(legacy_read_adapter=Legacy(),workflow_read_adapter=Workflow(),
                                  shadow_runner_factory=factory())
    async def run():
        return await asyncio.gather(mirror.mirror(request(request_id='A',user_id='U001')),
                                    mirror.mirror(request(request_id='B',user_id='U002')))
    a,b = asyncio.run(run())
    assert a.request_id == 'A' and b.request_id == 'B'
    assert a.old_result.result.product_ids == a.new_result.result.product_ids == ['A']
    assert b.old_result.result.product_ids == b.new_result.result.product_ids == ['B']


def test_snapshot_adapters_reject_another_mirror_capture_and_preserve_original_data():
    old,new = responses()
    req = request()
    before = old.model_dump_json(),new.model_dump_json()
    mirror = WorkflowMirrorRuntime(legacy_read_adapter=LegacyReadAdapter(req,old),
        workflow_read_adapter=WorkflowReadAdapter(req,new),shadow_runner_factory=factory())
    with pytest.raises(MirrorError): asyncio.run(mirror.mirror(request(request_id='different')))
    assert before == (old.model_dump_json(),new.model_dump_json())


def test_only_new_readonly_and_schema_dependencies_are_imported():
    tree = ast.parse(Path('services/workflow_mirror_runtime.py').read_text(encoding='utf-8'))
    forbidden = ('agents','orchestrator','redis','sqlalchemy','services.memory','services.order',
                 'services.mcp','services.query_workflow_service')
    assert not any(isinstance(n,ast.ImportFrom) and n.module and n.module.startswith(forbidden) for n in ast.walk(tree))
    assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in
        {'SupervisorOrchestrator','QueryWorkflowService','ProductRecAgent','InventoryAgent','MarketingCopyAgent'}
        for n in ast.walk(tree))


def test_builtin_replay_has_no_database_redis_or_memory_write_side_effects(monkeypatch):
    import socket,sqlite3,redis,redis.asyncio
    from services.memory_store import MemoryStore
    def denied(*args,**kwargs): pytest.fail('Real side effect attempted')
    async def denied_async(*args,**kwargs): pytest.fail('Real side effect attempted')
    req = request()
    old,new = responses()
    mirror = WorkflowMirrorRuntime(legacy_read_adapter=LegacyReadAdapter(req,old),
        workflow_read_adapter=WorkflowReadAdapter(req,new),shadow_runner_factory=factory())
    async def run():
        with monkeypatch.context() as guard:
            guard.setattr(socket.socket,'connect',denied)
            guard.setattr(sqlite3,'connect',denied)
            guard.setattr(redis.Redis,'execute_command',denied)
            guard.setattr(redis.asyncio.Redis,'execute_command',denied_async)
            guard.setattr(MemoryStore,'save_session',denied_async)
            return await mirror.mirror(req)
    assert asyncio.run(run()).comparison.outcome == 'MATCH'
