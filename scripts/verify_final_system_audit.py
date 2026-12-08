"""Read-only production audit evidence: isolated data, fake network, real local BGE.

No production files/configuration/database/index are written. Evidence and temporary
files live in a newly-created .test_runs directory. This is not production E2E.
"""
import asyncio
import json
import os
from pathlib import Path
import re
import socket
import sys
import time
import tracemalloc
import uuid
from collections import defaultdict
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', ANONYMIZED_TELEMETRY='FALSE')
original_connect = socket.socket.connect
def offline_connect(self, address):
    if isinstance(address, tuple) and address[0] in ('localhost', '127.0.0.1', '::1'):
        return original_connect(self, address)
    raise RuntimeError('Audit external network prohibited')
socket.socket.connect = offline_connect

import pytest
from sqlalchemy import event, text
from fastapi.testclient import TestClient
from config.settings import Settings
from models.schemas import Product
from models.memory_schemas import BehaviorEvent
from services.memory_store import MemoryStore
from services.recommendation_memory import RecommendationMemory, PersistentFeatureStore
from services.mcp_client import MCPClient
from tests.test_memory_adaptation import Clock, RNG
from tests.test_mcp_client_persistent_session import tool_result

WORK = ROOT / '.test_runs' / ('isolated-final-audit-' + uuid.uuid4().hex)
WORK.mkdir(parents=True)
metrics = defaultdict(list)
checks = []
report = {'isolation': 'temporary SQLite/Chroma, Fake LLM/Redis/MCP, offline socket guard'}

def check(name, condition):
    assert condition, name
    checks.append(name)

def summary(values):
    ordered = sorted(values)
    def percentile(p):
        x = (len(ordered)-1)*p; i = int(x)
        return ordered[i] + (ordered[min(i+1,len(ordered)-1)]-ordered[i])*(x-i)
    return {'count':len(values), 'mean':sum(values)/len(values), 'p50':percentile(.5),
            'p95':percentile(.95), 'max':max(values)}

def timed(obj, name, label):
    original = getattr(obj, name)
    async def wrapper(*args, **kwargs):
        start=time.perf_counter()
        try:return await original(*args, **kwargs)
        finally:metrics[label].append((time.perf_counter()-start)*1000)
    setattr(obj, name, wrapper)

class Cache:
    def __init__(self):self.keys={}; self.set_calls=0
    async def set(self, *args, **kwargs):self.set_calls+=1
    async def delete(self, key):self.keys.pop(key,None)

class ProfileLLM:
    def __init__(self):self.behaviors=[]
    async def ainvoke(self, messages):
        payload=json.loads(messages[-1].content.split('行为数据: ',1)[1])
        self.behaviors.append(payload)
        return SimpleNamespace(content=json.dumps({'segments':['active'],
            'preferred_categories':payload['explicit_preferences'].get('categories',[]),
            'price_range':[0,10000], 'rfm_score':{}, 'real_time_tags':{}}))

class CopyLLM:
    async def ainvoke(self, messages):
        ids=re.findall(r'ID:(\S+) 名称:',messages[-1].content)
        return SimpleNamespace(content=json.dumps([{'product_id':p,'copy':'合成商品推荐文案'} for p in ids]))

CATALOG=[Product(product_id='A',name='合成手机A',category='手机',price=200,stock=5,tags=['拍照']),
         Product(product_id='B',name='合成手机B',category='手机',price=100,stock=5),
         Product(product_id='C',name='合成耳机C',category='耳机',price=150,stock=5)]

class Source:
    product_repository=None
    async def search_products(self):return [p.model_copy(deep=True) for p in CATALOG]
    async def semantic_search_products(self, query, top_k):
        return {'hits':[{'product_id':p.product_id,'similarity':.9 if p.product_id=='A' else .2} for p in CATALOG]}

class Stocks:
    async def call_tool(self, name, arguments):
        assert name=='get_inventory_batch_stock'
        return {'stocks':dict.fromkeys(arguments['product_ids'],5),
                'sources':dict.fromkeys(arguments['product_ids'],'database')}

def make_store(filename, **overrides):
    settings=Settings(_env_file=None,database_url='sqlite+aiosqlite:///'+(WORK/filename).as_posix(),
        experiment_mode='thompson', **overrides)
    return MemoryStore(settings=settings, clock=Clock(), rng=RNG())

def integration():
    import main
    import orchestrator.graph as graph
    import agents.product_rec_agent as rec_module
    import services.recommendation_memory as memory_module
    from orchestrator.supervisor import SupervisorOrchestrator
    store=make_store('integration.sqlite')
    cache=Cache(); runtime=RecommendationMemory(store,PersistentFeatureStore(store,cache))
    timed(runtime,'prepare','memory_prepare'); timed(runtime,'complete','memory_complete')
    timed(store,'features','features_small')
    sup=SupervisorOrchestrator(memory_runtime=runtime)
    llm=ProfileLLM(); sup.user_profile_agent.llm=llm
    sup.marketing_copy_agent.llm=CopyLLM()
    sup.product_rec_agent.product_query_service=Source()
    sup.inventory_agent.inventory_query_service.mcp_client=Stocks()
    sup.inventory_agent.inventory_query_service.mcp_enabled=True
    timed(sup.user_profile_agent,'run','user_profile_fake')
    timed(sup.marketing_copy_agent,'run','marketing_fake')
    timed(sup.inventory_agent,'run','inventory_fake')
    orig=sup.product_rec_agent.run
    async def rec_run(**kw):
        start=time.perf_counter()
        try:return await orig(**kw)
        finally:metrics['product_rerank' if 'candidates' in kw else 'product_recall'].append((time.perf_counter()-start)*1000)
    sup.product_rec_agent.run=rec_run
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(memory_module,'_shared_runtime',runtime)
        patch.setattr(main,'supervisor',sup)
        patch.setattr(rec_module,'MOCK_PRODUCTS',[]);patch.setattr(rec_module,'SEMANTIC_CANDIDATES',[])
        for name in ('user_profile_agent','product_rec_agent','inventory_agent','marketing_copy_agent'):
            patch.setattr(graph,name,getattr(sup,name))
        patch.setattr(main,'rec_graph',graph.build_recommendation_graph())
        client=TestClient(main.app)  # deliberately no lifespan
        for u,c in [('U001','摄影'),('U002','音乐')]:
            for kind in ('preference','view','click'):
                payload={'event_id':u+kind,'user_id':u,'event_type':kind}
                payload.update(categories=[c]) if kind=='preference' else payload.update(product_id='A' if u=='U001' else 'C')
                check(u+kind+'_saved',client.post('/api/v1/behavior-events',json=payload).json()['status']=='saved')
        seen=[]
        for route in ('/api/v1/recommend','/api/v1/recommend/graph'):
            session='sup' if route.endswith('recommend') else 'graph'
            seq=[]
            for scene in ('300以内手机，拍照好','homepage','200以内耳机'):
                start=time.perf_counter()
                response=client.post(route,json={'user_id':'U001','session_id':session,'scene':scene,'num_items':2})
                metrics['http_fake'+('_graph' if session=='graph' else '_supervisor')].append((time.perf_counter()-start)*1000)
                check(session+scene+'_200',response.status_code==200)
                data=response.json(); seq.append(data)
            check(session+'_recover',[p['product_id'] for p in seq[0]['products']]==[p['product_id'] for p in seq[1]['products']])
            check(session+'_new_query',all(p['category']=='耳机' and p['price']<=200 for p in seq[2]['products']) and bool(seq[2]['products']))
            check(session+'_history_prompt',llm.behaviors[-2]['current_request']=='300以内手机，拍照好')
            check(session+'_score_consistent',all(p['score']==next(x['score'] for x in seq[0]['agent_results']['rerank' if session=='graph' else 'product_rec']['products'] if x['product_id']==p['product_id']) for p in seq[0]['products']))
            check(session+'_safe_dto','raw_analysis' not in json.dumps(seq[0]) and '_semantic_weight' not in json.dumps(seq[0]))
            seen.append(seq)
        check('routes_business_equal',[[p['product_id'] for p in r['products']] for r in seen[0]]==[[p['product_id'] for p in r['products']] for r in seen[1]])
        for u,category,pid in [('U001','摄影','A'),('U002','音乐','C')]:
            client.post('/api/v1/recommend',json={'user_id':u,'scene':'手机','num_items':1})
            behavior=llm.behaviors[-1]
            check(u+'_isolated',behavior['explicit_preferences']['categories']==[category] and behavior['recent_views']==[pid] and behavior['session_memory']=='[]')
        check('session_isolated',asyncio.run(store.restore_session('U002','sup'))==[] and asyncio.run(store.restore_session('U001','other'))==[])
        recreated=MemoryStore(store.settings.database_url,store.settings,store.clock,RNG())
        check('restart_restore',asyncio.run(recreated.restore_session('U001','sup'))[-1]['need']=='200以内耳机' and asyncio.run(recreated.features('U001'))['explicit_preferences']['categories']==['摄影'])
        asyncio.run(recreated.close())
        check('clear_session',client.delete('/api/v1/users/U001/sessions/sup').status_code==200 and asyncio.run(store.restore_session('U001','sup'))==[])
        cache.keys['features:v1:U001']='synthetic legacy'
        check('clear_user',client.delete('/api/v1/users/U001/memory').status_code==200 and not cache.keys and asyncio.run(store.features('U001'))['cold_start'])
        check('other_user_preserved',asyncio.run(store.features('U002'))['explicit_preferences']['categories']==['音乐'])
        store.clock.now+=1
        check('new_post_clear',client.post('/api/v1/behavior-events',json={'event_id':'new','user_id':'U001','event_type':'preference','categories':['运动']}).json()['status']=='saved')
        check('no_redis_publication',cache.set_calls==0)
        report['http_examples']=[{'route':r,'products':s[0]['products'],'memory':s[1]['memory'],'experiment':s[0]['experiment']} for r,s in zip(('supervisor','graph'),seen)]
        # More warm fake requests: profiling, not load/production throughput.
        for i in range(10):
            for route in ('/api/v1/recommend','/api/v1/recommend/graph'):
                start=time.perf_counter()
                response=client.post(route,json={'user_id':'U002','scene':'300以内手机，拍照好','num_items':2})
                assert response.status_code==200
                metrics['http_fake'+('_graph' if route.endswith('graph') else '_supervisor')].append((time.perf_counter()-start)*1000)
        client.close()
    asyncio.run(store.close())

async def mcp_risk():
    import services.mcp_client as module
    entered, release, order_started=asyncio.Event(),asyncio.Event(),asyncio.Event()
    calls=[]
    class Fake:
        async def __aenter__(self):return self
        async def __aexit__(self,*args):pass
        async def call_tool(self,name,args,**kw):
            calls.append(name)
            if name=='health_check':entered.set();await release.wait();return tool_result({'status':'ok'})
            order_started.set()
            return tool_result({'order_id':'SYNTHETIC','status':'SUCCESS','product_id':'A','quantity':1})
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module,'Client',lambda *a,**kw:Fake())
        client=MCPClient(enabled=True,timeout=.05,server=object())
        await client.start()
        first=asyncio.create_task(client.call_tool('health_check',{}));await entered.wait()
        result=await client.call_tool('place_order',{'user_id':'U001','product_id':'A','quantity':1})
        not_started=not order_started.is_set()
        release.set();await asyncio.wait_for(order_started.wait(),1)
        await first;await client.close()
        report['I08']={'caller_result':result,'not_started_at_timeout':not_started,
                       'executed_after_timeout':order_started.is_set(),'calls':calls}
        check('I08_reproduced',result is None and not_started and calls==['health_check','place_order'])

async def feature_profile():
    store=make_store('profile.sqlite')
    await store.initialize()
    await store.record_event(BehaviorEvent(event_id='pref',user_id='U001',event_type='preference',categories=['摄影']))
    rows=[{'id':str(i),'u':'U001','kind':'view' if i<5000 else 'click',
           'payload':json.dumps({'product_id':'A','categories':[]}), 't':store.clock()-10} for i in range(10000)]
    async with store.transaction() as conn:
        await conn.execute(text('INSERT INTO memory_events VALUES (:id,:u,:kind,:payload,:t)'),rows)
    del rows
    sql=[]; validation=[0.0]
    def before(conn,cursor,statement,parameters,context,many):context.audit_start=time.perf_counter()
    def after(conn,cursor,statement,parameters,context,many):
        sql.append((statement,(time.perf_counter()-context.audit_start)*1000))
    event.listen(store.engine.sync_engine,'before_cursor_execute',before)
    event.listen(store.engine.sync_engine,'after_cursor_execute',after)
    orig=store._validate_behavior_row
    def validate(row,user):
        start=time.perf_counter()
        try:return orig(row,user)
        finally:validation[0]+=(time.perf_counter()-start)*1000
    store._validate_behavior_row=validate
    await store.features('U001')
    samples=[]
    for _ in range(10):
        sql.clear();validation[0]=0; start=time.perf_counter(); data=await store.features('U001')
        total=(time.perf_counter()-start)*1000
        samples.append({'total_ms':total,'driver_sql_ms':sum(v for _,v in sql),
            'begin_immediate_ms':sum(v for s,v in sql if s=='BEGIN IMMEDIATE'),
            'paged_read_ms':sum(v for s,v in sql if 'ORDER BY occurred,event_id LIMIT 256' in s),
            'count_sql_ms':sum(v for s,v in sql if 'COUNT(CASE' in s),'schema_ms':validation[0]})
        assert data['view_count_24h']==data['click_count_1h']==5000 and data['explicit_preferences']['categories']==['摄影']
    report['features_10001']={'runs':10,'tracemalloc':False,
        'components':{k:summary([s[k] for s in samples]) for k in samples[0]},
        'note':'driver timings include SQL fetch and scheduling; residual includes cleanup, Python materialization, final schema and commit. Lock wait is not separable from BEGIN without controlled contention.'}
    traced=[]
    for _ in range(3):
        tracemalloc.start();start=time.perf_counter()
        await store.features('U001')
        traced.append({'latency_ms':(time.perf_counter()-start)*1000,
                       'peak_bytes':tracemalloc.get_traced_memory()[1]})
        tracemalloc.stop()
    report['features_tracemalloc']={'samples':traced,
        'note':'includes SQL event/Python validation instrumentation; Python allocation peak, not process RSS'}
    # Explicit bounded contention, only the temporary file.
    async with store.engine.connect() as blocker:
        await blocker.execute(text('BEGIN IMMEDIATE'))
        waiting=asyncio.Event()
        def before_wait(conn,cursor,statement,params,context,many):
            if statement=='BEGIN IMMEDIATE':waiting.set()
        event.listen(store.engine.sync_engine,'before_cursor_execute',before_wait)
        task=asyncio.create_task(store.features('U001'));await waiting.wait()
        begin=time.perf_counter();await asyncio.sleep(.05);await blocker.rollback()
        await task
        report['controlled_lock']={'wait_plus_feature_read_ms':(time.perf_counter()-begin)*1000,
            'latest_begin_immediate_ms':next(v for s,v in reversed(sql) if s=='BEGIN IMMEDIATE'),
            'note':'one synthetic 50ms lock-hold sample, not P95 or production lock distribution'}
        event.remove(store.engine.sync_engine,'before_cursor_execute',before_wait)
    await store.close()

def main():
    integration();asyncio.run(mcp_risk());asyncio.run(feature_profile())
    report['checks']=checks;report['profiling_ms']={k:summary(v) for k,v in metrics.items()}
    path=WORK/'FINAL_SYSTEM_LOCAL_EVIDENCE.json'
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print('AUDIT_EVIDENCE',path,flush=True)
    print('ASSERTIONS',len(checks),'I08',json.dumps(report['I08']),flush=True)
    print('PROFILE',json.dumps(report['features_10001']),flush=True)
    print('STAGES',json.dumps(report['profiling_ms']),flush=True)

if __name__=='__main__':main()
