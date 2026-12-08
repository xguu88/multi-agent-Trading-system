"""Controlled offline A/B of actual orchestration, not production benefit proof.

Legacy gets the same fixed Catalog through its candidates path. Synthetic cold
start profile and no-op memory exclude LLM/RAG/learning/storage side effects.
"""
import argparse
import asyncio
import json
from pathlib import Path
from time import perf_counter
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))

from pydantic import ValidationError
from agents.base_agent import BaseAgent
from agents.product_rec_agent import ProductRecAgent
from orchestrator.supervisor import SupervisorOrchestrator
from models.schemas import Product, RecommendationRequest, UserProfileResult
from models.memory_schemas import MemoryStatus, StrategyStatus
from models.workflow_request import WorkflowRequest
from models.runtime_config import RuntimeConfig
from services.product_catalog_adapter import ProductCatalogAdapter
from services.workflow_runtime_factory import WorkflowRuntimeFactory, WorkflowRuntimeError
from scripts.run_workflow_demo import offline_dependencies
from evaluation.workflow_quality_evaluator import WorkflowQualityEvaluator
from evaluation.workflow_ab_evaluator import WorkflowABEvaluator, ABObservation


class NoWriteMemory:
    features=None
    async def prepare(self,user_id,session_id,scene,context,request_id):
        return {'query':scene,'context':context,'memory':MemoryStatus(),
                'strategy':StrategyStatus(mode='disabled',strategy='relevance')}
    async def complete(self,prepared,*args):
        # Pure return, never Memory/Exposure persistence.
        return prepared['memory'],prepared['strategy']


class ColdProfile:
    async def run(self, **kwargs): return UserProfileResult(profile=None)


class FixedCandidatePort:
    def __init__(self,products,calls):
        # Do not construct production clients. Actual _execute/run remain intact.
        self.agent=object.__new__(ProductRecAgent)
        BaseAgent.__init__(self.agent,'product_rec',max_retries=1)
        self.products,self.calls=products,calls
    async def run(self, **kwargs):
        self.calls.append('product')
        kwargs.setdefault('candidates',[p.model_copy(deep=True) for p in self.products])
        return await self.agent.run(**kwargs)


def offline_branches():
    products=[Product(product_id=p.id,name=p.name,category=p.category,brand=p.brand,price=p.price,
        tags=p.features,description=p.description,stock=2) for p in ProductCatalogAdapter().list_products()]
    ports=offline_dependencies()
    calls=[]
    legacy=object.__new__(SupervisorOrchestrator)
    legacy.memory_runtime=NoWriteMemory()
    legacy.user_profile_agent=ColdProfile()
    legacy.product_rec_agent=FixedCandidatePort(products,calls)
    legacy.inventory_agent=ports['inventory_agent']
    legacy.marketing_copy_agent=ports['marketing_agent']
    runtime=WorkflowRuntimeFactory().create(RuntimeConfig(mode='DEMO'))
    return legacy,runtime,calls


async def execute_pairs(cases,legacy,runtime,calls):
    observations=[]
    for index,case in enumerate(cases):
        # Alternation reduces fixed branch-order bias, but is not a randomized
        # production experiment or evidence about real LLM latency.
        for branch in (('legacy','workflow') if index%2==0 else ('workflow','legacy')):
            start=perf_counter()
            status,products,inventory,code='failure',None,None,None
            executed,checked,blocked=False,None,None
            reason=None
            if branch=='legacy':
                before=len(calls)
                try:
                    response=await legacy.recommend(RecommendationRequest(user_id='synthetic-ab',scene=case.query,num_items=3))
                    status='success' if all(r.success for r in response.agent_results.values()) else 'failure'
                    products=response.products
                    inventory=getattr(response.agent_results.get('inventory'),'stock_states',None)
                    if status=='failure': code='LEGACY_AGENT_FAILED'
                except ValidationError:
                    code='LEGACY_VALIDATION_FAILED'
                except (ValueError,RuntimeError,TypeError) as exc:
                    code='LEGACY_EXECUTION_FAILED'
                executed=len(calls)>before
            else:
                evidence={}
                try:
                    response,evidence=await runtime.execute_with_evidence(WorkflowRequest(message=case.query,top_k=3))
                    status,products,inventory='success',response.products,response.inventory_status
                except ValidationError:
                    code='WORKFLOW_REQUEST_INVALID'
                except WorkflowRuntimeError as exc:
                    status='clarification' if exc.code=='WORKFLOW_NEEDS_CLARIFICATION' else 'failure'
                    code,evidence=exc.code,exc.evidence or {}
                stages=evidence.get('stages',{})
                reason=(evidence.get('intent') or {}).get('reason')
                executed=any(s in stages for s in ('PRODUCT','INVENTORY','MARKETING'))
                checked=any(s in stages for s in ('PLAN_GUARD','RESPONSE_GUARD'))
                blocked=any(stages.get(s) is False for s in ('PLAN_GUARD','RESPONSE_GUARD')) if checked else None
            observations.append(ABObservation(case_id=case.case_id,branch=branch,status=status,products=products,
                inventory=inventory,executed_business=executed,guard_checked=checked,guard_blocked=blocked,
                latency_ms=(perf_counter()-start)*1000,error_code=code,clarification_reason=reason))
    return observations


def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('--cases',type=Path,default=ROOT/'evaluation/real_world_cases.json')
    parser.add_argument('--output',type=Path,default=ROOT/'evaluation/stage92_ab_results.json')
    args=parser.parse_args(argv)
    cases=WorkflowQualityEvaluator.load_cases(args.cases)
    legacy,runtime,calls=offline_branches()
    observations=asyncio.run(execute_pairs(cases,legacy,runtime,calls))
    report=WorkflowABEvaluator().evaluate(cases,observations)
    report.update(evidence_boundary='synthetic_user_style_actual_supervisor_fixed_candidates_vs_DEMO_workflow',
        limitations=['No real LLM/RAG, Memory/Exposure writes, DB/Redis, orders or production traffic',
                    'Cold profile, same Catalog/candidate universe; deterministic copy and synthetic stock',
                    'Legacy has no comparable PlanGuard evidence; guard_block_rate unavailable for legacy'])
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='results'},ensure_ascii=False,indent=2))
    return 0 if report['paired_cases']==len(cases) and cases else 1


if __name__=='__main__': raise SystemExit(main())
