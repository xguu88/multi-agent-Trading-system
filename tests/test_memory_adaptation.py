"""Offline closure tests: fake LLM/cache, temporary SQLite, controlled RNG."""
import asyncio
from datetime import datetime, timezone
import json
import time
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest
from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

from agents.user_profile_agent import UserProfileAgent
from agents.product_rec_agent import ProductRecAgent
from config.settings import Settings
from models.memory_schemas import BehaviorEvent, FeedbackEvent
from models.schemas import Product, UserProfile, InventoryResult, MarketingCopyResult, ProductRecResult, UserProfileResult
from services.memory_store import MemoryStore, AttributionError
from services.recommendation_memory import RecommendationMemory, PersistentFeatureStore


def run(coro):
    return asyncio.run(coro)


class Clock:
    def __init__(self): self.now = time.time()
    def __call__(self): return self.now


class RNG:
    def __init__(self): self.calls = []
    def random(self): return 1.0  # turn off epsilon branch deterministically
    def betavariate(self, a, b):
        self.calls.append((a, b))
        return a / (a + b)
    def choice(self, values): return values[0]


@pytest.fixture
def store(tmp_path):
    clock, rng = Clock(), RNG()
    url = 'sqlite+aiosqlite:///' + (tmp_path / 'durable.sqlite').as_posix()
    settings = Settings(_env_file=None, database_url=url, experiment_mode='thompson',
                        session_history_limit=2, session_ttl_seconds=60,
                        experiment_window_seconds=10, experiment_daily_reward_limit=100)
    instance = MemoryStore(url, settings, clock, rng)
    yield instance
    run(instance.close())


def item(pid='A', price=200, tags=None):
    return Product(product_id=pid, name=pid, category='手机', price=price, stock=5, tags=tags or [])


def event(eid='event', user='u', **kw):
    return BehaviorEvent(event_id=eid, user_id=user, event_type='view', product_id='A', **kw)


async def exposure(store, user='u', session=None):
    selected, aid = await store.assign(user, session, str(time.time_ns()))
    eid = await store.expose(user, aid, selected.strategy, [item()])
    return selected, eid


def test_session_isolation_limits_expiry_and_no_implicit_session(store):
    async def scenario():
        for query in ['old', 'middle', 'new']:
            await store.save_session('u', 's', query, [item()])
        assert [r['need'] for r in await store.restore_session('u','s')] == ['middle','new']
        assert await store.restore_session('other','s') == []
        assert await store.restore_session('u','other') == []
        assert await store.restore_session('u',None) == []
        store.clock.now += 61
        assert await store.restore_session('u','s') == []
    run(scenario())


def test_current_requirement_overrides_memory_and_clear_race(store):
    async def scenario():
        runtime = RecommendationMemory(store)
        await store.save_session('u','s','5000以内手机',[item()])
        p = await runtime.prepare('u','s','推荐耳机',{},'r1')
        assert p['query'] == '推荐耳机' and p['memory'].restored_turns == 1
        assert (await runtime.prepare('u','s','homepage',{},'r2'))['query'] == '5000以内手机'
        store.clock.now += 1
        await store.clear_session('u','s')
        await store.save_session('u','s','stale',[item()],prepared_at=p['prepared_at'])
        assert await store.restore_session('u','s') == []
    run(scenario())


def test_event_idempotency_isolation_and_persistence(store):
    async def scenario():
        e=event()
        assert await store.record_event(e) == 'saved'
        assert await store.record_event(e) == 'duplicate'
        with pytest.raises(AttributionError):
            await store.record_event(e.model_copy(update={'user_id':'other'}))
        assert (await store.features('u'))['view_count_24h'] == 1
        assert (await store.features('other'))['cold_start']
        recreated = MemoryStore(store.settings.database_url, store.settings, store.clock)
        try:
            assert (await recreated.features('u'))['recent_views'] == ['A']
        finally: await recreated.close()
    run(scenario())


@pytest.mark.parametrize('payload',[
    {'event_type':'purchase','product_id':'A'},
    {'event_type':'view','product_id':'A','extra':'bad'},
    {'event_type':'preference','categories':['x'*101]},
    {'event_type':'view','product_id':'A','occurred_at':'2020-01-01T00:00:00Z'},
    {'event_type':'view','product_id':'A','occurred_at':'2026-01-01T00:00:00'},
])
def test_event_boundary_rejects_forged_purchase_and_unbounded_data(payload):
    with pytest.raises(ValidationError):
        BehaviorEvent(event_id='e',user_id='u',**payload)


class FakeLLM:
    def __init__(self): self.calls=[]
    async def ainvoke(self,messages):
        self.calls.append(messages)
        return SimpleNamespace(content=json.dumps({'segments':['active'], 'preferred_categories':[],
            'price_range':[0,10000], 'rfm_score':{}, 'real_time_tags':{}}))


class Cache:
    def __init__(self): self.data={}
    async def set(self,k,v,ex=None): self.data[k]=(v,ex)
    async def delete(self,k): self.data.pop(k,None)


def test_history_enters_real_profile_prompt_cold_start_is_empty(store):
    async def scenario():
        cache=Cache(); features=PersistentFeatureStore(store,cache)
        agent=UserProfileAgent(); agent.llm=FakeLLM(); agent.feature_store=features
        await store.record_event(event())
        await store.record_event(BehaviorEvent(event_id='pref',user_id='u',event_type='preference',categories=['手机']))
        result=await agent.run(user_id='u',context={})
        prompt=agent.llm.calls[-1][-1].content
        assert result.success and 'explicit_preferences' in prompt and 'historical_behavior' in prompt
        assert 'A' in prompt
        assert not cache.data  # SQLite facts enter the prompt without a write-only snapshot.
        await agent.run(user_id='new',context={})
        cold=agent.llm.calls[-1][-1].content
        assert '"recent_views": []' in cold and '"recent_purchases": []' in cold
        assert '充电器' not in cold and '299' not in cold
        await store.clear_user('u'); await features.clear_cache('u')
        assert (await store.features('u'))['cold_start']
        assert 'features:v1:u' not in cache.data
    run(scenario())


def test_feedback_updates_parameters_once_and_fresh_decision_uses_them(store):
    async def scenario():
        chosen,eid=await exposure(store,session='stable')
        before=await store.stats()
        f=FeedbackEvent(event_id='f',user_id='u',exposure_id=eid,kind='click',product_id='A')
        assert await store.feedback(f) == 'updated'
        assert await store.feedback(f) == 'duplicate'
        assert await store.feedback(f.model_copy(update={'event_id':'f2'})) == 'already_rewarded'
        assert sum(r['alpha'] for r in await store.stats()) == sum(r['alpha'] for r in before)+1
        assert (await store.assign('u','stable','r2'))[0].group == chosen.group
        # Favor the previously unselected arm with a trusted, recorded exposure;
        # fixed assignments ensure the test does not hand-edit posterior rows.
        store.settings.experiment_mode='fixed'
        other=next(u for u in ('v'+str(i) for i in range(100)) if run_hash(store,u)!=chosen.group)
        selected,other_id=await exposure(store,other)
        await store.feedback(FeedbackEvent(event_id='other-feedback',user_id=other,exposure_id=other_id,kind='click',product_id='A'))
        # One more reward to break the tie, using another exposure, not replay.
        _,other_id=await exposure(store,other)
        await store.feedback(FeedbackEvent(event_id='other-feedback2',user_id=other,exposure_id=other_id,kind='click',product_id='A'))
        store.settings.experiment_mode='thompson'
        rng=RNG(); recreated=MemoryStore(store.settings.database_url,store.settings,store.clock,rng)
        try:
            assert (await recreated.assign('fresh',None,'next'))[0].group==selected.group
            assert any(a>2 for a,b in rng.calls)
            assert await recreated.stats()==await store.stats()
        finally: await recreated.close()
    run(scenario())


def run_hash(store,user):
    import hashlib
    bucket=int(hashlib.sha256((store.EXPERIMENT+':'+user).encode()).hexdigest()[:8],16)%100
    return 'control' if bucket<50 else 'treatment_value'


def test_unrelated_exposure_and_unverified_purchase_rejected(store):
    async def scenario():
        _,eid=await exposure(store)
        for user,pid,kind,order in [('other','A','click',None),('u','OUTSIDE','click',None),('u','A','purchase','forged')]:
            with pytest.raises(AttributionError):
                await store.feedback(FeedbackEvent(event_id=user+pid+kind,user_id=user,exposure_id=eid,kind=kind,product_id=pid,order_id=order))
        assert all(r['alpha']==2 for r in await store.stats())
    run(scenario())


def test_expiry_settlement_is_delayed_and_idempotent(store):
    async def scenario():
        _,eid=await exposure(store)
        assert await store.settle()==0
        assert all(r['beta']==2 for r in await store.stats())
        store.clock.now += 11
        assert await store.settle()==1 and await store.settle()==0
        assert sum(r['beta'] for r in await store.stats())==5
        with pytest.raises(AttributionError):
            await store.feedback(FeedbackEvent(event_id='late',user_id='u',exposure_id=eid,kind='click',product_id='A'))
    run(scenario())


def test_concurrent_writes_do_not_lose_events_or_rewards(store):
    async def scenario():
        await store.initialize()
        events=[event(str(i)) for i in range(12)]
        await asyncio.gather(*(store.record_event(e) for e in events),store.record_event(events[0]))
        assert (await store.features('u'))['view_count_24h']==12
        exposures=await asyncio.gather(*(exposure(store,session='s') for _ in range(8)))
        f=[FeedbackEvent(event_id='f'+str(i),user_id='u',exposure_id=eid,kind='click',product_id='A') for i,(_,eid) in enumerate(exposures)]
        await asyncio.gather(*(store.feedback(e) for e in f),store.feedback(f[0]))
        assert sum(r['alpha'] for r in await store.stats())==12
    run(scenario())


def test_strategies_change_execution_without_bypassing_hard_constraints():
    async def scenario():
        agent=ProductRecAgent()
        agent.llm=FakeLLM()
        candidates=[item('photo',200,['拍照']),item('cheap',100),item('too_expensive',1000,['拍照'])]
        relevance=await agent.run(candidates=candidates,num_items=3,query='300以内手机，拍照好',strategy='relevance')
        value=await agent.run(candidates=candidates,num_items=3,query='300以内手机，拍照好',strategy='value')
        assert [p.product_id for p in relevance.products]==['photo','cheap']
        assert [p.product_id for p in value.products]==['cheap','photo']
        assert not agent.llm.calls
    run(scenario())


def wire_pipeline(monkeypatch,runtime):
    import main
    import orchestrator.graph as graph
    import services.recommendation_memory as module
    from orchestrator.supervisor import SupervisorOrchestrator
    monkeypatch.setattr(module,'_shared_runtime',runtime)
    sup=SupervisorOrchestrator(memory_runtime=runtime)
    profile=UserProfileAgent(); profile.llm=FakeLLM()
    rec=ProductRecAgent(); rec.llm=FakeLLM()
    async def recall(profile,limit,intent):
        return rec._filter_and_score([item('photo',200,['拍照']),item('cheap',100)],intent)
    rec._recall=recall
    class Inventory:
        async def run(self,**kw): return InventoryResult(available_products=[p.product_id for p in kw['products']])
    class Copy:
        async def run(self,**kw): return MarketingCopyResult(copies=[])
    sup.user_profile_agent=profile; sup.product_rec_agent=rec
    sup.inventory_agent=Inventory(); sup.marketing_copy_agent=Copy()
    monkeypatch.setattr(main,'supervisor',sup)
    for name in ['user_profile_agent','product_rec_agent','inventory_agent','marketing_copy_agent']:
        monkeypatch.setattr(graph,name,getattr(sup,name))
    monkeypatch.setattr(main,'rec_graph',graph.build_recommendation_graph())
    return TestClient(main.app),profile


def test_actual_api_paths_share_memory_and_feedback_policy(monkeypatch,store):
    client,profile=wire_pipeline(monkeypatch,RecommendationMemory(store))
    first=client.post('/api/v1/recommend',json={'user_id':'u','session_id':'s','scene':'300以内手机，拍照好','num_items':2}).json()
    second=client.post('/api/v1/recommend/graph',json={'user_id':'u','session_id':'s','num_items':2}).json()
    assert first['memory']['restored_turns']==0 and second['memory']['restored_turns']==1
    assert first['experiment']['group']==second['experiment']['group']
    assert '300以内手机' in profile.llm.calls[-1][-1].content
    eid=first['experiment']['exposure_id']; assert eid
    payload={'event_id':'feedback','user_id':'u','exposure_id':eid,'kind':'click','product_id':first['products'][0]['product_id']}
    assert client.post('/api/v1/feedback',json=payload).json()['status']=='updated'
    assert client.post('/api/v1/feedback',json=payload).json()['status']=='duplicate'
    assert client.post('/api/v1/feedback',json={**payload,'group':'control'}).status_code==422
    assert client.post('/api/v1/experiments/rec_strategy/outcome',params={'group':'control','success':True}).status_code==410
    assert client.delete('/api/v1/users/u/sessions/s').json()['status']=='cleared'
    assert run(store.restore_session('u','s'))==[]


def test_api_writes_fail_explicitly_and_read_falls_back(monkeypatch,store):
    client,_=wire_pipeline(monkeypatch,RecommendationMemory(store))
    async def unavailable(*args,**kw): raise OperationalError('safe',{},Exception('offline'))
    monkeypatch.setattr(store,'record_event',unavailable)
    assert client.post('/api/v1/behavior-events',json=event().model_dump(mode='json')).status_code==503
    monkeypatch.setattr(store,'restore_session',unavailable)
    monkeypatch.setattr(store,'features',unavailable)
    monkeypatch.setattr(store,'assign',unavailable)
    response=client.post('/api/v1/recommend',json={'user_id':'u','session_id':'s','scene':'手机'})
    assert response.status_code==200
    assert response.json()['memory']['degraded'] and response.json()['experiment']['mode']=='fallback'
    assert response.json()['experiment']['exposure_id'] is None


def test_no_exposure_when_actual_strategy_not_used(store):
    async def scenario():
        runtime=RecommendationMemory(store)
        prepared=await runtime.prepare('u',None,'手机',{},'r')
        memory,selected=await runtime.complete(prepared,'u',None,[item()],
            ProductRecResult(products=[item()],data={'executed_strategy':'legacy'}),UserProfileResult())
        assert selected.exposure_id is None and selected.error_code=='STRATEGY_NOT_EXECUTED'
    run(scenario())


def test_post_feedback_real_request_uses_updated_posterior(monkeypatch,store):
    client,_=wire_pipeline(monkeypatch,RecommendationMemory(store))
    query={'user_id':'u','scene':'300以内手机，拍照好','num_items':2}
    initial=client.post('/api/v1/recommend',json=query).json()
    assert initial['experiment']['strategy']=='relevance'
    assert initial['products'][0]['product_id']=='photo'
    # Fixed A/B users provide actual exposures for the other arm; no direct
    # counter edits and no fake client-supplied experiment/group overrides.
    store.settings.experiment_mode='fixed'
    other=next('v'+str(i) for i in range(100) if run_hash(store,'v'+str(i))=='treatment_value')
    for i in range(2):
        response=client.post('/api/v1/recommend/graph',json={**query,'user_id':other}).json()
        assert response['products'][0]['product_id']=='cheap'
        feedback={'event_id':f'reward-{i}','user_id':other,'exposure_id':response['experiment']['exposure_id'],
                  'kind':'click','product_id':'cheap'}
        assert client.post('/api/v1/feedback',json=feedback).json()['status']=='updated'
    store.settings.experiment_mode='thompson'
    recreated=MemoryStore(store.settings.database_url,store.settings,store.clock,RNG())
    import services.recommendation_memory as module
    monkeypatch.setattr(module,'_shared_runtime',RecommendationMemory(recreated))
    # Graph is compiled already, yet reads persistent parameters at invocation.
    updated=client.post('/api/v1/recommend/graph',json={**query,'user_id':'fresh'}).json()
    assert updated['experiment']['strategy']=='value'
    assert updated['products'][0]['product_id']=='cheap'
    run(recreated.close())


def test_orders_are_verified_memory_not_client_purchase_and_clear_keeps_business_rows(store):
    async def scenario():
        _,eid=await exposure(store)
        # Temporary minimal order table, not the real OrderService/stock workflow.
        async with store.transaction() as conn:
            await conn.execute(text('CREATE TABLE orders (order_id TEXT PRIMARY KEY,user_id TEXT,product_id TEXT,status TEXT,created_time TEXT)'))
            stamp=datetime.fromtimestamp(store.clock.now,timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
            await conn.execute(text("INSERT INTO orders VALUES ('order','u','A','SUCCESS',:t)"),{'t':stamp})
        assert (await store.features('u'))['recent_purchases']==['A']
        f=FeedbackEvent(event_id='purchase',user_id='u',exposure_id=eid,kind='purchase',product_id='A',order_id='order')
        assert await store.feedback(f)=='updated'
        _,eid2=await exposure(store)
        with pytest.raises(AttributionError) as exc:
            await store.feedback(f.model_copy(update={'event_id':'reuse','exposure_id':eid2}))
        assert exc.value.code=='ORDER_ALREADY_ATTRIBUTED'
        store.clock.now += 1
        await store.clear_user('u')
        assert (await store.features('u'))['recent_purchases']==[]
        async with store.transaction() as conn:
            assert await conn.scalar(text('SELECT count(*) FROM orders'))==1
    run(scenario())


def test_event_without_timestamp_retry_after_clear_cannot_resurrect_history(store):
    async def scenario():
        e=event(); await store.record_event(e)
        store.clock.now += 1
        await store.clear_user('u')
        assert await store.record_event(e)=='duplicate'
        assert (await store.features('u'))['recent_views']==[]
    run(scenario())


def test_user_event_api_idempotent_with_server_timestamp(monkeypatch,store):
    client,_=wire_pipeline(monkeypatch,RecommendationMemory(store))
    payload={'event_id':'browser','user_id':'u','event_type':'view','product_id':'A'}
    assert client.post('/api/v1/behavior-events',json=payload).json()['status']=='saved'
    assert client.post('/api/v1/behavior-events',json=payload).json()['status']=='duplicate'
    assert client.post('/api/v1/behavior-events',json={**payload,'event_type':'purchase'}).status_code==422


def test_fixed_mode_stable_across_instances_and_feedback(store):
    async def scenario():
        store.settings.experiment_mode='fixed'
        selected,eid=await exposure(store,session='one')
        await store.feedback(FeedbackEvent(event_id='f',user_id='u',exposure_id=eid,kind='click',product_id='A'))
        recreated=MemoryStore(store.settings.database_url,store.settings,store.clock,RNG())
        try:
            assert (await recreated.assign('u','different','r2'))[0].group==selected.group
        finally: await recreated.close()
    run(scenario())


def test_memory_length_retention_and_clear_user(store):
    async def scenario():
        runtime=RecommendationMemory(store)
        await store.save_session('u','s','x'*2000,[item()])
        await store.record_event(event())
        prepared=await runtime.prepare('u','s','homepage',{},'r')
        assert prepared['query']=='x'*2000
        assert len(prepared['context']['session_memory'])<=store.settings.session_prompt_chars
        assert json.loads(prepared['context']['session_memory']) == []
        assert 'SESSION_PROMPT_OMITTED' in prepared['memory'].error_codes
        store.clock.now += 31*86400
        assert (await store.features('u'))['cold_start']
        await store.save_session('u','s','new',[item()])
        await store.clear_user('u')
        assert await store.restore_session('u','s')==[]
    run(scenario())


def test_independent_engines_concurrent_updates_share_persisted_counts(store):
    async def scenario():
        other=MemoryStore(store.settings.database_url,store.settings,store.clock,RNG())
        try:
            await store.initialize(); await other.initialize()
            await asyncio.gather(*(s.record_event(event(f'e{i}')) for i,s in enumerate([store,other]*4)))
            assert (await other.features('u'))['view_count_24h']==8
            exposures=await asyncio.gather(*(exposure(s,session='s') for s in [store,other]*3))
            await asyncio.gather(*(s.feedback(FeedbackEvent(event_id=f'f{i}',user_id='u',
                exposure_id=eid,kind='click',product_id='A')) for i,(s,(_,eid)) in enumerate(zip([store,other]*3,exposures))))
            assert sum(r['alpha'] for r in await store.stats())==10
            assert await other.stats()==await store.stats()
        finally: await other.close()
    run(scenario())


def test_clear_during_request_does_not_create_false_exposure(store):
    async def scenario():
        runtime=RecommendationMemory(store)
        prepared=await runtime.prepare('u','s','手机',{},'r')
        store.clock.now+=1
        await store.clear_session('u','s')
        _,strategy=await runtime.complete(prepared,'u','s',[item()],
            ProductRecResult(products=[item()],data={'executed_strategy':prepared['strategy'].strategy}),UserProfileResult())
        assert strategy.exposure_id is None and strategy.error_code=='STRATEGY_NOT_ASSIGNED'
        assert await store.restore_session('u','s')==[]
    run(scenario())
