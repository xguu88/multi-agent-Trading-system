"""Opt-in Step15 composition; the Stage14 evaluator and execution stay unchanged."""
import argparse
import asyncio
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from collections import Counter
from evaluation.e2e.agent_adapter import AgentAdapter
from evaluation.e2e.baseline_adapter import BaselineAdapter
from evaluation.e2e.benchmark_case import BenchmarkInput, E2EEvidence, load_cases
from evaluation.e2e.evidence_collector import SharedExecution
from evaluation.e2e.e2e_evaluator import E2EEvaluator
from evaluation.e2e.metrics import metric as stage14_metric
from agents.user_query_agent import UserQueryAgent
from services.query_planner import QueryPlanner
from services.real_llm_client import RealLLMClient, CallBudget
from evaluation.llm_runtime_config import LLMRuntimeConfig

ROOT=Path(__file__).resolve().parent


def metric(n,d):
    return stage14_metric(n,d,eligible=d)


def select_cases(cases, phase):
    if phase not in {'smoke','full','repeat'}: raise ValueError('LLM_PHASE_INVALID')
    if phase!='smoke': return tuple(cases)
    # Fixed round-robin by DATASET CATEGORY, not predictions or gold constraints.
    buckets={name:[c for c in cases if c.category==name] for name in sorted({c.category for c in cases})}
    chosen=[]
    while len(chosen)<min(50,len(cases)):
        for rows in buckets.values():
            if rows and len(chosen)<50: chosen.append(rows.pop(0))
    return tuple(chosen)


def error_label(evidence, clients):
    preflight=[c.preflight_error for c in clients if c.preflight_error]
    if preflight: return preflight[-1]
    errors=[row['error'] for client in clients for row in client.observations if row['error']]
    if errors: return errors[-1]
    code=evidence.error_code or ''
    if 'TIMEOUT' in code: return 'LLM_TIMEOUT'
    if 'JSON' in code: return 'LLM_JSON_ERROR'
    if 'SCHEMA' in code or code in {'PLANNER_UNKNOWN_CAPABILITY','PLANNER_FORBIDDEN_CAPABILITY'}: return 'LLM_SCHEMA_ERROR'
    if any(g is not None and not g.success for g in (evidence.intent_guard,evidence.plan_guard)):
        return 'LLM_GUARD_REJECT'
    return code or None


def schema_observations(row, clients):
    # Only observable Agent boundary admissions are counted; unknown != success.
    intent=None;planner=None
    if clients[0].observations and clients[0].observations[-1]['json_valid'] is True:
        if row.intent_guard is not None: intent=True
        elif row.stage=='QUERY' and row.error_code=='LLM_SCHEMA_INVALID': intent=False
    if clients[1].observations and clients[1].observations[-1]['json_valid'] is True:
        if row.plan is not None or row.error_code in {'PLANNER_NEEDS_CLARIFICATION','PLANNER_REJECTED'}: planner=True
        elif row.stage=='PLANNER' and row.error_code and ('SCHEMA' in row.error_code or row.error_code in {
            'PLANNER_UNKNOWN_CAPABILITY','PLANNER_FORBIDDEN_CAPABILITY'}): planner=False
    return intent,planner


class RealLLMBenchmark:
    def __init__(self, config, budget, *, shared=None, transport=None):
        self.config,self.budget,self.transport=config,budget,transport
        self.shared=shared or SharedExecution(agent_provenance='real_llm')
        if self.shared.agent_provenance!='real_llm': raise ValueError('REAL_PROVENANCE_REQUIRED')
        self.baseline=BaselineAdapter(UserQueryAgent(),QueryPlanner(),self.shared.snapshot)

    async def run(self,cases,*,repeats=1,checkpoint=None):
        if repeats not in {1,3}: raise ValueError('LLM_REPEAT_INVALID')
        if len({c.case_id for c in cases})!=len(cases): raise ValueError('DUPLICATE_CASE')
        runs=[]
        for repeat in range(repeats):
            rows=[];details=[]
            runs.append({'repeat':repeat+1,'evidence':rows,'requests':details})
            for i,case in enumerate(cases):
                request=BenchmarkInput(case_id=case.case_id,query=case.query)
                clients=[RealLLMClient(self.config,budget=self.budget,transport=self.transport) for _ in range(2)]
                agent=AgentAdapter(lambda _:clients[0],lambda _:clients[1],self.shared.snapshot,allow_real=True)
                for source in (('baseline','agent') if i%2==0 else ('agent','baseline')):
                    start=perf_counter()
                    try:
                        decision=await (self.baseline if source=='baseline' else agent).run(request)
                        row=await self.shared.collect(request,source,decision,start)
                    except Exception as exc:
                        # Benchmark observation boundary: safe type only, never fallback.
                        row=E2EEvidence(case_id=case.case_id,query_hash=hashlib.sha256(case.query.encode()).hexdigest(),
                            source=source,provenance='real_llm' if source=='agent' else 'rule_execution',status='failure',
                            error_code='BENCHMARK_PROGRAM_ERROR',stage='RUNNER',error_type=type(exc).__name__[:64],
                            latency_ms=(perf_counter()-start)*1000,environment_hash=self.shared.environment_hash,
                            llm_call_count=sum(c.call_count for c in clients) if source=='agent' else 0)
                    if source=='agent':
                        calls=[{'stage':stage,**r} for client,stage in zip(clients,('QUERY','PLANNER')) for r in client.observations]
                        def total(field):
                            return sum(r[field] for r in calls) if calls and all(r[field] is not None for r in calls) else None
                        row=E2EEvidence.model_validate({**row.model_dump(),'token_input':total('input_tokens'),
                            'token_output':total('output_tokens'),'cost':total('estimated_cost')})
                        schemas=schema_observations(row,clients)
                        details.append({'case_id':case.case_id,**self.config.public_metadata(),
                            'timestamp':datetime.now(timezone.utc).isoformat(),'error':error_label(row,clients),
                            'stage':row.stage,'cause_code':row.error_code,'intent_schema_valid':schemas[0],
                            'planner_schema_valid':schemas[1], 'preflight_errors':[c.preflight_error for c in clients if c.preflight_error],
                            'calls':calls})
                    rows.append(row)
                if checkpoint is not None: checkpoint(runs)
        return runs


def stability(runs):
    ids=sorted({r.case_id for run in runs for r in run['evidence'] if r.source=='agent'})
    result={}
    for field in ('intent','plan'):
        eligible=changed=missing=0
        for case_id in ids:
            rows=[next((r for r in run['evidence'] if r.source=='agent' and r.case_id==case_id),None) for run in runs]
            if len(rows)!=3 or any(r is None or getattr(r,field) is None for r in rows): missing+=1;continue
            eligible+=1
            values=[getattr(r,field) for r in rows]
            changed+=any(v!=values[0] for v in values[1:])
        result[field+'_variance']={**metric(changed,eligible),'missing_or_ineligible':missing,
            'definition':'case with at least one unequal value across all three observed outputs; NOT numeric variance'}
    return result


def summarize(cases,runs):
    reports=[]
    for run in runs:
        raw=E2EEvaluator().evaluate(cases,run['evidence'])
        # Keep Stage14's raw report verbatim (including its legacy Fake scope text).
        # Explicit outer label overrides that provenance description, NOT metrics.
        calls=[c for request in run['requests'] for c in request['calls']]
        schemas=[r[k] for r in run['requests'] for k in ('intent_schema_valid','planner_schema_valid')]
        errors=Counter(r['error'] for r in run['requests'] if r['error'])
        metrics={
            'json_valid_rate':{**metric(sum(c['json_valid'] is True for c in calls),len(calls)),
                               'unobserved':sum(c['json_valid'] is None for c in calls)},
            'schema_valid_rate':{**metric(sum(s is True for s in schemas),sum(s is not None for s in schemas)),
                                'missing_or_not_attempted':sum(s is None for s in schemas)},
        }
        metrics['by_stage']={}
        for stage,key in [('QUERY','intent_schema_valid'),('PLANNER','planner_schema_valid')]:
            attempted=[c for c in calls if c['stage']==stage]
            observed=[r[key] for r in run['requests'] if r[key] is not None]
            metrics['by_stage'][stage]={
                'json_valid_rate':metric(sum(c['json_valid'] is True for c in attempted),len(attempted)),
                'schema_valid_rate':metric(sum(observed),len(observed)),
                'schema_missing_or_not_attempted':len(run['requests'])-len(observed)}
        costs={field:sum(c[field] for c in calls) if calls and all(c[field] is not None for c in calls) else None
               for field in ('input_tokens','output_tokens','total_tokens','estimated_cost')}
        differences={key:(raw['agent'][key]['rate']-raw['baseline'][key]['rate'])
                     if raw['agent'][key]['rate'] is not None and raw['baseline'][key]['rate'] is not None else None
                     for key in ('intent_accuracy','constraint_f1','plan_accuracy','clarification_accuracy')}
        categories={category:E2EEvaluator().evaluate([c for c in cases if c.category==category],
            [r for r in run['evidence'] if r.case_id in {c.case_id for c in cases if c.category==category}])
            for category in sorted({c.category for c in cases})}
        reports.append({'repeat':run['repeat'],'stage14_metrics':raw,'per_category_stage14_metrics':categories,'llm_reliability':metrics,
                        'usage_and_estimated_cost':costs,'error_counts':dict(errors),'paired_differences':differences})
    return {'status':'EXECUTED','scope':'real transport; same Stage14 synthetic execution, no Memory; not production efficacy',
            'legacy_evaluator_scope_note':'Nested Stage14 paired scope says fake_llm; retained verbatim, not the actual provenance of these runs.',
            'cases':len(cases),'runs':reports,'stability':stability(runs)}


def dump(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def main(argv=None):
    parser=argparse.ArgumentParser(description='Opt-in real LLM benchmark. No retry, repair or fallback.')
    parser.add_argument('--phase',choices=['smoke','full','repeat'],default='smoke')
    parser.add_argument('--authorize-real',action='store_true')
    parser.add_argument('--max-calls',type=int,required=True)
    parser.add_argument('--max-estimated-cost',type=float,required=True)
    parser.add_argument('--budget-currency',choices=['CNY','USD'],required=True)
    parser.add_argument('--prerequisite',type=Path)
    parser.add_argument('--credential-file',type=Path,help='Explicit file; reads ONLY LLM_API_KEY or ECOM_LLM_API_KEY')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    if not args.authorize_real: raise ValueError('REAL_CALL_AUTHORIZATION_REQUIRED')
    env=None
    if args.credential_file is not None:
        from dotenv import dotenv_values
        values=dotenv_values(args.credential_file)
        credential=values.get('LLM_API_KEY') or values.get('ECOM_LLM_API_KEY')
        if not credential: raise ValueError('LLM_CREDENTIAL_REQUIRED')
        env={**os.environ,'LLM_API_KEY':credential}
    config=LLMRuntimeConfig.from_env(env)
    if args.budget_currency!=config.currency: raise ValueError('LLM_BUDGET_CURRENCY_MISMATCH')
    if config.temperature!=0.0: raise ValueError('CONTROLLED_TEMPERATURE_REQUIRED')
    if args.max_calls<1 or args.max_estimated_cost<0: raise ValueError('LLM_BUDGET_INVALID')
    root=(ROOT/'reports').resolve();output=args.output.resolve()
    if not output.is_relative_to(root) or output.suffix!='.json': raise ValueError('REPORT_PATH_INVALID')
    evidence=output.with_name(output.stem+'_evidence.json')
    if output.exists() or evidence.exists(): raise ValueError('EXPERIMENT_OVERWRITE_FORBIDDEN')
    dataset=ROOT/'datasets/ecommerce_e2e_cases.json'
    digest=hashlib.sha256(dataset.read_bytes()).hexdigest()
    runner=RealLLMBenchmark(config,CallBudget(args.max_calls,args.max_estimated_cost))
    if args.phase!='smoke':
        if args.prerequisite is None: raise ValueError('PRIOR_PHASE_REQUIRED')
        prior=json.loads(args.prerequisite.read_text(encoding='utf-8'))
        expected='smoke' if args.phase=='full' else 'full'
        if (prior.get('status')!='EXECUTED' or prior.get('phase')!=expected or prior.get('dataset_sha256')!=digest
                or prior.get('model_config')!=config.public_metadata() or prior.get('environment_hash')!=runner.shared.environment_hash):
            raise ValueError('PRIOR_PHASE_MISMATCH')
    cases=select_cases(load_cases(),args.phase)
    output.parent.mkdir(parents=True,exist_ok=True)
    metadata={'phase':args.phase,'dataset_sha256':digest,'environment_hash':runner.shared.environment_hash,
              'model_config':config.public_metadata(),'prompt_mode':'unchanged_agents','memory_enabled':False}
    def checkpoint(runs):
        # Sanitized evidence only; no query, Prompt or original model response.
        dump(evidence,{'status':'PARTIAL','metadata':metadata,'runs':[{'repeat':r['repeat'],
            'evidence':[v.model_dump(mode='json') for v in r['evidence']],'requests':r['requests']} for r in runs]})
    runs=asyncio.run(runner.run(cases,repeats=3 if args.phase=='repeat' else 1,checkpoint=checkpoint))
    report={**summarize(cases,runs),**metadata,'budget_calls':runner.budget.calls,'reserved_upper_estimate':runner.budget.reserved_cost}
    dump(output,report)
    saved=json.loads(evidence.read_text(encoding='utf-8'));saved['status']='EXECUTED';dump(evidence,saved)
    print(json.dumps({'status':'EXECUTED','cases':len(cases),'calls':runner.budget.calls}))


if __name__=='__main__':
    # CLI errors may include validation input/credentials: print safe type ONLY.
    try: main()
    except (ValueError, KeyError, OSError) as exc:
        print(json.dumps({'status':'CONFIGURATION_FAILED','error_type':type(exc).__name__}))
        raise SystemExit(2) from None
