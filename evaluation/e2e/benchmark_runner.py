"""Offline composition and collection. Evaluator is deliberately separate."""
import asyncio,json,os,hashlib,argparse
from pathlib import Path
from time import perf_counter
from agents.user_query_agent import UserQueryAgent
from services.query_planner import QueryPlanner
from services.llm_client import FakeLLMClient
from .benchmark_case import BenchmarkInput,E2EEvidence,load_cases
from .baseline_adapter import BaselineAdapter
from .agent_adapter import AgentAdapter
from .evidence_collector import SharedExecution


def fixed_intent_client(request):
    # Protocol fixture ONLY: does not read gold, run Parser or pretend semantic
    # intelligence. Results cannot prove model improvement.
    return FakeLLMClient({'task_type':'recommend','categories':['phone'],'hard_constraints':{},'soft_preferences':[]})


def fixed_planner_client(request):
    return FakeLLMClient({'task_type':'recommend','steps':[{'capability':n,'purpose':'offline_fixture'} for n in (
        'product_retrieval','inventory_check','marketing_generation')]})


class BenchmarkRunner:
    def __init__(self,shared,baseline,agent):
        self.shared,self.adapters=shared,{'baseline':baseline,'agent':agent}
        for adapter in self.adapters.values():
            if adapter.snapshot!=shared.snapshot: raise ValueError('BENCHMARK_SNAPSHOT_MISMATCH')

    async def run(self,cases):
        if len({c.case_id for c in cases})!=len(cases): raise ValueError('DUPLICATE_CASE')
        rows=[]
        for i,case in enumerate(cases):
            request=BenchmarkInput(case_id=case.case_id,query=case.query)
            for source in (('baseline','agent') if i%2==0 else ('agent','baseline')):
                start=perf_counter()
                try:
                    decision=await self.adapters[source].run(request)
                    rows.append(await self.shared.collect(request,source,decision,start))
                except Exception as exc:
                    # Observation boundary, not a fallback: retain a failed row,
                    # safe exception type and continue OTHER benchmark samples.
                    rows.append(E2EEvidence(case_id=request.case_id,query_hash=hashlib.sha256(request.query.encode()).hexdigest(),source=source,
                        provenance='rule_execution' if source=='baseline' else 'fake_llm',
                        status='failure',error_code='BENCHMARK_PROGRAM_ERROR',stage='RUNNER',
                        error_type=type(exc).__name__[:64],latency_ms=(perf_counter()-start)*1000,
                        llm_call_count=0 if source=='baseline' else None,environment_hash=self.shared.environment_hash))
        return rows


def offline_runner(*,shared=None,intent_factory=fixed_intent_client,planner_factory=fixed_planner_client):
    if os.getenv('USE_FAKE_LLM','true').casefold()!='true': raise ValueError('REAL_LLM_NOT_ALLOWED')
    shared=shared or SharedExecution()
    return BenchmarkRunner(shared,BaselineAdapter(UserQueryAgent(),QueryPlanner(),shared.snapshot),
        AgentAdapter(intent_factory,planner_factory,shared.snapshot))


def main(argv=None):
    from .e2e_evaluator import E2EEvaluator
    cli=argparse.ArgumentParser(description='Offline fake-only E2E benchmark; no production services')
    root=Path(__file__).resolve().parents[1]
    cli.add_argument('--output',type=Path,default=root/'reports/stage14_e2e_results.json')
    cli.add_argument('--evidence-output',type=Path,default=root/'reports/stage14_e2e_evidence.json')
    args=cli.parse_args(argv)
    targets=[args.output.resolve(),args.evidence_output.resolve()]
    # Only isolated report JSON can be written; never source/dataset/business DB.
    report_root=(root/'reports').resolve()
    if len(set(targets))!=2 or any(not p.is_relative_to(report_root) or p.suffix!='.json' for p in targets):
        raise ValueError('BENCHMARK_OUTPUT_INVALID')
    cases=load_cases();runner=offline_runner();rows=asyncio.run(runner.run(cases))
    report=E2EEvaluator(top_k=runner.shared.top_k).evaluate(cases,rows)
    report['run_metadata']={'llm_mode':'fixed_fake_fixture','memory_enabled':False,
        'catalog_mode':'local_synthetic_json','inventory_mode':'fixed_synthetic_snapshot',
        'environment_hash':runner.shared.environment_hash,'dataset_sha256':hashlib.sha256((root/'datasets/ecommerce_e2e_cases.json').read_bytes()).hexdigest()}
    for path,data in [(args.output,report),(args.evidence_output,[r.model_dump(mode='json') for r in rows])]:
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print('STAGE14_SUMMARY='+json.dumps({'dataset':len(cases),'baseline':report['baseline']['status_counts'],
        'agent':report['agent']['status_counts'],'output':str(args.output)},ensure_ascii=False))


if __name__=='__main__': main()
