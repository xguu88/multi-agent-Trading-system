"""Common execution/response path. No gold, filters or new business rules."""
from contextvars import ContextVar
import hashlib,json
from time import perf_counter
from types import SimpleNamespace
from models.planner_schema import ExecutionPlan,ExecutionStep,StepName,TaskType
from models.schemas import InventoryResult,MarketingCopyResult,StockState
from models.query_workflow_context import QueryWorkflowContext
from models.workflow_execution_context import WorkflowExecutionContext
from orchestrator.capability_graph_executor import CapabilityGraphExecutor
from orchestrator.capability_graph_state import CapabilityExecutionContext
from orchestrator.workflow_lifecycle_nodes import ResponseBuildNode
from services.query_agent_adapter import QueryAgentAdapter,QueryAgentGraphState
from services.workflow_capability_definitions import build_execution_registry,DEFAULT_SCHEMA_CATALOG
from services.planner_guard import PlannerGuard
from services.product_catalog_adapter import ProductCatalogAdapter
from services.product_retrieval_service import ProductRetrievalService,CatalogProductAgentPort
from services.product_ranking_service import ProductRankingService
from services.workflow_response_guard import WorkflowResponseGuard
from .benchmark_case import E2EEvidence,GuardObservation,IntentFields


class OfflineInventory:
    def __init__(self,stocks): self.stocks=dict(stocks)
    async def run(self,*,products):
        states={p.product_id:StockState(stock=self.stocks[p.product_id],
            status='degraded_in_stock' if self.stocks[p.product_id]>0 else 'out_of_stock',source='product_stock') for p in products}
        return InventoryResult(available_products=[pid for pid,s in states.items() if s.stock>0],stock_states=states,degraded=True)


class OfflineMarketing:
    async def run(self,*,products,user_profile):
        return MarketingCopyResult(copies=[{'product_id':p.product_id,'copy':'离线合成商品展示说明'} for p in products])


class SharedExecution:
    def __init__(self,*,catalog=None,stocks=None,top_k=5,agent_provenance='fake_llm'):
        if agent_provenance not in {'fake_llm','real_llm'}: raise ValueError('AGENT_PROVENANCE_INVALID')
        self.agent_provenance=agent_provenance
        if type(top_k) is not int or not 1<=top_k<=20: raise ValueError('BENCHMARK_LIMIT_INVALID')
        self.catalog=catalog or ProductCatalogAdapter()
        rows=self.catalog.list_products()
        stocks=dict(stocks) if stocks is not None else {p.id:(0 if i%7==0 else 5) for i,p in enumerate(rows)}
        if set(stocks)!={p.id for p in rows} or any(type(v) is not int or v<0 for v in stocks.values()):
            raise ValueError('BENCHMARK_STOCK_INVALID')
        self.top_k=top_k;self.current_intent=ContextVar('benchmark_current_intent')
        self.stocks=stocks
        self.product=CatalogProductAgentPort(ProductRetrievalService(self.catalog),self.current_intent.get,ProductRankingService())
        self.registry=build_execution_registry(product_adapter=self.product,inventory_adapter=OfflineInventory(stocks),
                                                marketing_adapter=OfflineMarketing())
        self.executor=CapabilityGraphExecutor(self.registry)
        self.snapshot=self.executor.snapshot
        self.environment_hash=hashlib.sha256(json.dumps({'catalog':[p.model_dump() for p in rows],
            'stocks':stocks,'top_k':top_k,'marketing':'offline_fixed_v1','executor':'capability_v2',
            'registry_version':self.snapshot.registry_version,'manifest_hash':self.snapshot.manifest_hash},sort_keys=True,
            ensure_ascii=True,separators=(',',':')).encode()).hexdigest()

    async def collect(self,request,source,decision,start):
        payload={}
        try:
            return await self._collect(request,source,decision,start,payload)
        except Exception as exc:
            # Preserve the actual progress already observed; never turn an
            # execution/projection failure into 'no execution' or success.
            payload.update(status='failure',response=None,error_code='BENCHMARK_PROGRAM_ERROR',
                stage='COLLECTION',error_type=type(exc).__name__[:64],latency_ms=(perf_counter()-start)*1000)
            return E2EEvidence(**payload)

    async def _collect(self,request,source,decision,start,payload):
        payload.update(dict(case_id=request.case_id,query_hash=hashlib.sha256(request.query.encode()).hexdigest(),
            source=source,provenance='rule_execution' if source=='baseline' else self.agent_provenance,
            status=decision.status if decision.status!='ready' else 'failure',error_code=decision.error_code,
            stage=decision.stage,intent=IntentFields.from_intent(decision.intent) if decision.intent is not None else None,
            plan=decision.plan,intent_guard=decision.intent_guard,llm_call_count=decision.llm_call_count,
            memory_enabled=decision.memory_enabled,environment_hash=self.environment_hash,latency_ms=0.0))
        if decision.status=='ready':
            proposed={'task_type':'recommend','steps':[{'capability':n,'purpose':'benchmark_projection'} for n in decision.plan]}
            guarded=PlannerGuard().validate_llm_plan(proposed,decision.intent,self.snapshot)
            payload['plan_guard']=GuardObservation(success=guarded.success,error_code=guarded.error_code)
            if not guarded.success:
                payload.update(status='rejected',error_code=guarded.error_code,stage='PLANNER')
            else:
                token=self.current_intent.set(decision.intent)
                payload['executor_started']=True
                try:
                    workflow=QueryWorkflowContext(top_k=self.top_k,strategy='relevance')
                    state=await self.executor.execute(guarded.validated_plan,context=CapabilityExecutionContext(
                        intent=decision.intent,workflow=workflow))
                finally: self.current_intent.reset(token)
                payload['capability_evidence']=state.evidence
                if state.error is not None:
                    payload.update(status='failure',error_code=state.error.code,stage=state.error.stage)
                else:
                    # Use the unchanged legacy adapter and ResponseBuild; no second
                    # stock selector, retrieval, ranking or response business rule.
                    view=SimpleNamespace(intent=decision.intent,top_k=self.top_k,strategy='relevance',user_profile=None,results={})
                    for ref in state.plan.capabilities:
                        spec=next(s for s in self.snapshot.capabilities if s.name==ref.capability_name)
                        parsed=DEFAULT_SCHEMA_CATALOG[(spec.output_schema.id,spec.output_schema.version)].model_validate(state.results[spec.result_key].payload)
                        data=QueryAgentAdapter._payload(view,ref.step_name,parsed)
                        data['_agent']={'name':parsed.agent_name,'success':parsed.success,'degraded':parsed.degraded}
                        view.results[spec.result_key]=data
                    v1=ExecutionPlan(intent=decision.intent,task_type=TaskType.RECOMMEND,
                        steps=[ExecutionStep(step_name=StepName(r.step_name)) for r in state.plan.capabilities],
                        need_inventory=True,need_marketing=True,need_order=False,confidence=decision.intent.confidence)
                    response=ResponseBuildNode().build(QueryAgentGraphState(intent=decision.intent,plan=v1,
                        completed_steps=list(state.completed_steps),results=view.results,
                        context=WorkflowExecutionContext(top_k=self.top_k,strategy='relevance')))
                    candidates=state.results['products'].payload['products']
                    result=WorkflowResponseGuard(ranked_candidates=candidates,top_k=self.top_k).validate(response)
                    payload['response_guard']=GuardObservation(success=result.success,error_code=result.error_code)
                    payload.update(status='success' if result.success else 'failure',
                        response=response if result.success else None,error_code=result.error_code,stage=None if result.success else 'RESPONSE')
        payload['latency_ms']=(perf_counter()-start)*1000
        return E2EEvidence(**payload)
