"""Step15 transport and paired collection tests; ONLY httpx.MockTransport."""
import asyncio
import json
from unittest.mock import patch
import httpx
import pytest
from pydantic import SecretStr, ValidationError
from evaluation.llm_runtime_config import LLMRuntimeConfig
from evaluation.real_llm_benchmark import RealLLMBenchmark, select_cases, summarize, stability, main
from evaluation.e2e.benchmark_case import load_cases, BenchmarkInput, E2EEvidence
from evaluation.e2e.agent_adapter import AgentAdapter
from evaluation.e2e.evidence_collector import SharedExecution
from services.real_llm_client import RealLLMClient, CallBudget, RealLLMTransportError
from services.llm_client import LLMJSONError


def config(**changes):
    return LLMRuntimeConfig(provider='deepseek',base_url='https://api.example.test',model='synthetic-model',
        api_key=SecretStr('PRIVATE_SENTINEL'),input_price=1.0,output_price=2.0,**changes)


def response(content,usage=True,**changes):
    value={'choices':[{'message':{'content':content},'finish_reason':'stop'}]}
    if usage: value['usage']={'prompt_tokens':30,'completion_tokens':20,'total_tokens':50}
    return httpx.Response(200,json=value|changes)


INTENT={'task_type':'recommend','categories':['phone'],'hard_constraints':{},'soft_preferences':[]}
PLAN={'task_type':'recommend','steps':[{'capability':n,'purpose':'fixture'} for n in
    ('product_retrieval','inventory_check','marketing_generation')]}


@pytest.mark.parametrize('provider,url,key',[('openai_compatible','https://example.test/v1','s'),
    ('deepseek','https://api.deepseek.com','s'),('local','http://127.0.0.1:9001/v1',None)])
def test_provider_configuration(provider,url,key):
    c=LLMRuntimeConfig(provider=provider,base_url=url,model='fixture',api_key=SecretStr(key) if key else None)
    assert c.temperature==0 and 'api_key' not in c.model_dump()


@pytest.mark.parametrize('changes',[{'mode':'demo'},{'timeout':0.0},{'temperature':float('nan')},
    {'base_url':'http://remote.test'},{'base_url':'https://s:secret@remote.test'},
    {'base_url':'https://remote.test?key=x'},{'provider':'unknown'},{'api_key':None}])
def test_invalid_config(changes):
    data=config().model_dump()|{'api_key':SecretStr('s')}|changes
    with pytest.raises(ValidationError): LLMRuntimeConfig.model_validate(data)


def test_real_transport_message_and_usage():
    seen=[]
    def handler(request):
        seen.append(request)
        assert request.url.path=='/chat/completions'
        body=json.loads(request.content)
        assert body['temperature']==0 and body['response_format']=={'type':'json_object'}
        assert body['messages'][1]['content']=='private query'
        return response('{"ok":true}')
    client=RealLLMClient(config(),budget=CallBudget(2,1.0),transport=httpx.MockTransport(handler))
    assert asyncio.run(client.generate_json('system','private query'))=={'ok':True}
    row=client.observations[0]
    assert row['total_tokens']==50 and row['estimated_cost']==70/1e6
    assert len(seen)==1 and client.call_count==1
    assert 'private query' not in json.dumps(row) and 'PRIVATE_SENTINEL' not in repr(client.config)


def test_deepseek_can_disable_thinking_without_prompt_change():
    def handler(request):
        body=json.loads(request.content)
        assert body['thinking']=={'type':'disabled'}
        assert body['messages'][0]['content']=='unaltered'
        return response('{}')
    client=RealLLMClient(config(thinking='disabled'),budget=CallBudget(1,1.0),transport=httpx.MockTransport(handler))
    asyncio.run(client.generate_json('unaltered','u'))


@pytest.mark.parametrize('error,expected',[(httpx.ReadTimeout('private'),'LLM_TIMEOUT'),
    (httpx.ConnectError('private'),'LLM_TRANSPORT_ERROR')])
def test_transport_error_no_retry(error,expected):
    calls=[]
    def handler(request):calls.append(1);raise error
    client=RealLLMClient(config(),budget=CallBudget(2,1.0),transport=httpx.MockTransport(handler))
    with pytest.raises((TimeoutError,RealLLMTransportError)) as exc:asyncio.run(client.generate_json('s','u'))
    assert len(calls)==1 and client.observations[0]['error']==expected
    assert 'private' not in str(exc.value)


@pytest.mark.parametrize('status',[301,401,429,500])
def test_http_error_not_retry(status):
    calls=[]
    def handler(request):calls.append(1);return httpx.Response(status,text='PRIVATE_SENTINEL')
    client=RealLLMClient(config(),budget=CallBudget(2,1.0),transport=httpx.MockTransport(handler))
    with pytest.raises(RealLLMTransportError,match='LLM_HTTP_ERROR'):asyncio.run(client.generate_json('s','u'))
    assert len(calls)==1


def test_bad_json_preserves_tokens_no_repair():
    client=RealLLMClient(config(),budget=CallBudget(2,1.0),transport=httpx.MockTransport(lambda _:response('```json\n{}\n```')))
    with pytest.raises(LLMJSONError):asyncio.run(client.generate_json('s','u'))
    assert client.observations[0]['json_valid'] is False and client.observations[0]['input_tokens']==30


@pytest.mark.parametrize('raw',[[],{}, {'choices':[]}, {'choices':[{'message':{'content':None}}]}])
def test_protocol_invalid(raw):
    client=RealLLMClient(config(),budget=CallBudget(1,1.0),transport=httpx.MockTransport(lambda _:httpx.Response(200,json=raw)))
    with pytest.raises(RealLLMTransportError,match='LLM_PROTOCOL_ERROR'):asyncio.run(client.generate_json('s','u'))


def test_usage_missing_stays_null():
    client=RealLLMClient(config(),budget=CallBudget(1,1.0),transport=httpx.MockTransport(lambda _:response('{}',usage=False)))
    asyncio.run(client.generate_json('s','u'))
    assert client.observations[0]['estimated_cost'] is None and client.observations[0]['total_tokens'] is None


def test_whole_call_timeout_not_just_socket_timeout():
    async def handler(_):
        await asyncio.sleep(1)
        return response('{}')
    client=RealLLMClient(config(timeout=0.01),budget=CallBudget(1,1.0),transport=httpx.MockTransport(handler))
    with pytest.raises(TimeoutError):asyncio.run(client.generate_json('s','u'))
    assert client.call_count==1 and client.observations[0]['error']=='LLM_TIMEOUT'


def test_prices_required_and_long_input_rejected_before_call():
    c=LLMRuntimeConfig(provider='local',base_url='http://localhost:8001/v1',model='fixture')
    client=RealLLMClient(c,budget=CallBudget(1,1.0),transport=httpx.MockTransport(lambda _:pytest.fail('called')))
    with pytest.raises(RealLLMTransportError,match='PRICING_REQUIRED'):asyncio.run(client.generate_json('s','u'))
    assert client.preflight_error=='LLM_PRICING_REQUIRED' and client.call_count==0
    with pytest.raises(RealLLMTransportError,match='INPUT_BUDGET_EXCEEDED'):
        asyncio.run(client.generate_json('s','x'*20000))
    assert client.call_count==0


@pytest.mark.parametrize('reason',['length','content_filter','tool_calls'])
def test_incomplete_generation_not_used(reason):
    raw={'choices':[{'message':{'content':'{}'},'finish_reason':reason}]}
    client=RealLLMClient(config(),budget=CallBudget(1,1.0),transport=httpx.MockTransport(lambda _:httpx.Response(200,json=raw)))
    with pytest.raises(RealLLMTransportError,match='LLM_INCOMPLETE_OUTPUT'):asyncio.run(client.generate_json('s','u'))


def test_budget_before_network_and_between_clients():
    budget=CallBudget(1,1.0);calls=[]
    def handler(_):calls.append(1);return response('{}')
    first=RealLLMClient(config(),budget=budget,transport=httpx.MockTransport(handler))
    second=RealLLMClient(config(),budget=budget,transport=httpx.MockTransport(handler))
    asyncio.run(first.generate_json('s','u'))
    with pytest.raises(RealLLMTransportError,match='BUDGET_EXHAUSTED'):asyncio.run(second.generate_json('s','u'))
    assert len(calls)==1 and second.call_count==0
    cheap=RealLLMClient(config(),budget=CallBudget(1,0.0),transport=httpx.MockTransport(handler))
    with pytest.raises(RealLLMTransportError):asyncio.run(cheap.generate_json('s','u'))
    assert len(calls)==1


@pytest.mark.parametrize('calls,cost',[(0,1.0),(True,1.0),(1,float('nan')),(1,-1.0)])
def test_budget_invalid(calls,cost):
    with pytest.raises(ValueError):CallBudget(calls,cost)


def fixture_transport(*,intent=INTENT,plan=PLAN):
    def handler(request):
        system=json.loads(request.content)['messages'][0]['content']
        payload=plan if '任务规划Agent' in system else intent
        return response(json.dumps(payload))
    return httpx.MockTransport(handler)


def test_paired_run_reuses_unchanged_stage14_pipeline():
    runner=RealLLMBenchmark(config(),CallBudget(4,1.0),transport=fixture_transport())
    cases=load_cases()[:1];runs=asyncio.run(runner.run(cases))
    baseline,agent=runs[0]['evidence']
    assert baseline.status==agent.status=='success'
    assert baseline.environment_hash==agent.environment_hash
    assert agent.provenance=='real_llm' and agent.llm_call_count==2 and agent.token_input==60
    assert len(agent.capability_evidence)==3 and agent.response_guard.success
    report=summarize(cases,runs)
    assert report['runs'][0]['llm_reliability']['json_valid_rate']['rate']==1
    assert report['runs'][0]['llm_reliability']['schema_valid_rate']['denominator']==2
    assert report['runs'][0]['usage_and_estimated_cost']['total_tokens']==100
    assert report['stability']['intent_variance']['rate'] is None


@pytest.mark.parametrize('intent,error',[(123,'LLM_SCHEMA_INVALID'),
    ({'task_type':'recommend','categories':['unknown-category'],'hard_constraints':{}},None)])
def test_schema_or_guard_failure_kept_no_executor(intent,error):
    runner=RealLLMBenchmark(config(),CallBudget(2,1.0),transport=fixture_transport(intent=intent))
    runs=asyncio.run(runner.run(load_cases()[:1]));row=runs[0]['evidence'][1]
    assert row.status in {'failure','rejected','clarification'} and not row.executor_started
    assert row.llm_call_count==1
    if error:assert row.error_code==error


def test_planner_unknown_capability_no_fallback():
    bad={'task_type':'recommend','steps':[{'capability':'order_create','purpose':'bad'}]}
    runner=RealLLMBenchmark(config(),CallBudget(2,1.0),transport=fixture_transport(plan=bad))
    runs=asyncio.run(runner.run(load_cases()[:1]))
    row=runs[0]['evidence'][1]
    assert row.error_code=='PLANNER_FORBIDDEN_CAPABILITY' and row.status=='failure' and not row.executor_started


def test_budget_failure_is_explicit_retained_and_no_rule_fallback():
    runner=RealLLMBenchmark(config(),CallBudget(1,1.0),transport=fixture_transport())
    runs=asyncio.run(runner.run(load_cases()[:2]))
    agents=[r for r in runs[0]['evidence'] if r.source=='agent']
    assert all(r.status=='failure' and not r.executor_started for r in agents)
    assert len(runs[0]['evidence'])==4 and runner.budget.calls==1
    assert all(r['error']=='LLM_BUDGET_EXHAUSTED' for r in runs[0]['requests'])


def test_checkpoint_retains_completed_pairs_on_interruption():
    runner=RealLLMBenchmark(config(),CallBudget(4,1.0),transport=fixture_transport())
    saved=[]
    def stop(runs):
        saved.extend(runs[0]['evidence'])
        raise KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):asyncio.run(runner.run(load_cases()[:2],checkpoint=stop))
    assert len(saved)==2


def test_mock_transport_not_accepted_by_default_fake_adapter():
    shared=SharedExecution()
    client=RealLLMClient(config(),budget=CallBudget(2,1.0),transport=fixture_transport())
    adapter=AgentAdapter(lambda _:client,lambda _:client,shared.snapshot)
    case=load_cases()[0]
    with pytest.raises(TypeError,match='FAKE_LLM_CLIENT_REQUIRED'):
        asyncio.run(adapter.run(BenchmarkInput(case_id=case.case_id,query=case.query)))
    assert client.call_count==0


def test_phase_selection_and_stability_three_runs():
    cases=load_cases();smoke=select_cases(cases,'smoke')
    assert len(smoke)==50 and {c.category for c in smoke}=={c.category for c in cases}
    assert select_cases(cases,'full')==cases and smoke==select_cases(cases,'smoke')
    runner=RealLLMBenchmark(config(),CallBudget(6,1.0),transport=fixture_transport())
    runs=asyncio.run(runner.run(cases[:1],repeats=3))
    assert stability(runs)['intent_variance']['rate']==0
    assert stability(runs)['plan_variance']['denominator']==1
    runs[1]['evidence']=[r for r in runs[1]['evidence'] if r.source!='agent']
    assert stability(runs)['plan_variance']['rate'] is None


def test_cli_requires_authorization_before_loading_config():
    with patch.object(LLMRuntimeConfig,'from_env',side_effect=AssertionError('config touched')):
        with pytest.raises(ValueError,match='AUTHORIZATION_REQUIRED'):
            main(['--max-calls','100','--max-estimated-cost','1','--budget-currency','USD','--output','unused.json'])


def test_budget_currency_cannot_silently_mix_dollars_and_yuan():
    with patch.object(LLMRuntimeConfig,'from_env',return_value=config()):
        with pytest.raises(ValueError,match='CURRENCY_MISMATCH'):
            main(['--authorize-real','--max-calls','100','--max-estimated-cost','2',
                  '--budget-currency','CNY','--output','unused.json'])


def test_cli_cannot_write_outside_evaluation_reports(tmp_path):
    with patch.object(LLMRuntimeConfig,'from_env',return_value=config()):
        with pytest.raises(ValueError,match='REPORT_PATH_INVALID'):
            main(['--authorize-real','--max-calls','100','--max-estimated-cost','2',
                  '--budget-currency','USD','--output',str(tmp_path/'result.json')])


def test_reliability_empty_and_evaluator_no_reexecution():
    assert summarize([],[])['runs']==[]
    runner=RealLLMBenchmark(config(),CallBudget(2,1.0),transport=fixture_transport())
    cases=load_cases()[:1];runs=asyncio.run(runner.run(cases))
    with patch.object(RealLLMBenchmark,'run',side_effect=AssertionError('rerun')):
        assert summarize(cases,runs)==summarize(cases,runs)
