"""Independent DEMO / injected business-interface Runtime. No production switch.

REALISTIC builds only a read adapter and existing InventoryAgent with explicitly
injected query dependency. Never builds DB/Redis/MCP clients or a Marketing LLM.
"""
from contextvars import ContextVar

from pydantic import TypeAdapter, ValidationError

from models.runtime_config import RuntimeConfig
from models.schemas import Product, AgentResult
from models.planner_schema import ExecutionPlan, StepName
from models.query_intent_schema import ValidatedUserIntent
from services.product_catalog_adapter import ProductCatalogAdapter, CatalogProduct, ProductCatalogError
from services.product_retrieval_service import ProductRetrievalService, CatalogProductAgentPort
from services.product_ranking_service import ProductRankingService
from services.workflow_catalog_adapter import WorkflowCatalogAgentAdapter
from services.workflow_response_guard import record_ranked_candidates
from services.query_workflow_service import QueryWorkflowService, WorkflowError
from orchestrator.query_graph_executor import QueryGraphExecutor

_scope = ContextVar('independent_workflow_runtime_evidence', default=None)


class WorkflowRuntimeError(WorkflowError):
    success = False
    def __init__(self, error_code, stage, *, evidence=None, cause_code=None):
        super().__init__(error_code,stage=stage,cause_code=cause_code or error_code)
        self.evidence = evidence


def _record(stage, passed):
    evidence = _scope.get()
    if evidence is not None:
        evidence['stages'][stage] = passed


def _intent():
    evidence = _scope.get()
    if evidence is None or not isinstance(evidence.get('intent'), ValidatedUserIntent):
        raise WorkflowRuntimeError('RUNTIME_INTENT_MISSING', 'PRODUCT')
    return evidence['intent']


class _Observer:
    def record(self, stage, passed): _record(stage, passed)


class _AgentPort:
    def __init__(self, port, stage): self.port, self.stage = port, stage
    async def run(self, **kwargs):
        try:
            result = await self.port.run(**kwargs)
        except Exception as exc:
            _record(self.stage, False)
            evidence = _scope.get()
            if evidence is not None:
                evidence['failure'] = {
                    'error_code': getattr(exc, 'error_code', f'{self.stage}_DEPENDENCY_FAILED'),
                    'stage': self.stage,
                    'cause_code': getattr(exc, 'cause_code', None) or 'DEPENDENCY_EXECUTION_FAILED',
                }
            raise
        valid = isinstance(result, AgentResult) and result.success is True
        _record(self.stage, valid)
        evidence = _scope.get()
        if evidence is not None and isinstance(result, AgentResult):
            if self.stage == 'QUERY' and isinstance(result.data.get('intent'), ValidatedUserIntent):
                evidence['intent'] = result.data['intent']
            if self.stage == 'PLANNER' and isinstance(result.data.get('execution_plan'), ExecutionPlan):
                plan = result.data['execution_plan']
                if evidence.get('intent') is None:
                    evidence['intent'] = plan.intent  # Explicit homepage only.
                if (isinstance(plan.steps,list) and len(plan.steps) <= 4
                    and all(isinstance(getattr(step,'step_name',None),StepName) for step in plan.steps)):
                    evidence['plan_steps'] = [step.step_name.value for step in plan.steps]
            if result.degraded:
                evidence['degraded_stages'].append(self.stage)
        return result


class _Retrieval:
    def __init__(self, service): self.service = service
    def search_products(self, intent):
        result = self.service.search_products(intent)
        _record('RETRIEVAL', True)
        return result


class _Ranking:
    def __init__(self): self.service = ProductRankingService()
    def rank(self, intent, products):
        result = self.service.rank(intent, products)
        _record('RANKING', True)
        return result
    def score(self, intent, product): return self.service.score(intent, product)


class _SnapshotCatalog:
    def __init__(self, products): self.products = tuple(products)
    def list_products(self): return list(self.products)


class _QueriedProductPort:
    def __init__(self, query, ranking): self.query, self.ranking = query, ranking
    async def run(self, **kwargs):
        intent = _intent()
        rows = {}
        for category in intent.categories or [None]:
            try:
                batch = await self.query.search_products(category=category, max_price=intent.price_max)
            except (OSError, TimeoutError, ConnectionError) as exc:
                _record('PRODUCT_QUERY', False)
                raise WorkflowRuntimeError('PRODUCT_QUERY_FAILED', 'PRODUCT') from exc
            try:
                if not isinstance(batch, list) or len(batch) > 2000:
                    raise ValueError('PRODUCT_QUERY_BATCH_INVALID')
                batch = TypeAdapter(list[Product]).validate_python([
                    p.model_dump(warnings=False) if isinstance(p, Product) else p for p in batch])
                for product in batch:
                    if product.product_id in rows and product != rows[product.product_id]:
                        raise ValueError('PRODUCT_QUERY_CONFLICT')
                    rows[product.product_id] = product
                if len(rows) > 2000: raise ValueError('PRODUCT_QUERY_BATCH_INVALID')
            except (ValidationError, ValueError) as exc:
                _record('PRODUCT_QUERY', False)
                raise WorkflowRuntimeError('PRODUCT_QUERY_SCHEMA_ERROR', 'PRODUCT') from exc
        _record('PRODUCT_QUERY', True)
        try:
            # Metadata translation only: reuse exact existing filtering/ranking.
            metadata = [CatalogProduct(id=p.product_id,name=p.name,category=p.category,brand=p.brand,
                price=p.price,features=p.tags,description=p.description) for p in rows.values()]
        except ValidationError as exc:
            raise WorkflowRuntimeError('PRODUCT_QUERY_METADATA_UNSUPPORTED', 'PRODUCT') from exc
        retrieval = _Retrieval(ProductRetrievalService(_SnapshotCatalog(metadata)))
        result = await CatalogProductAgentPort(retrieval, _intent, self.ranking).run(**kwargs)
        # Preserve upstream product snapshot, NOT a synthetic DEMO stock overlay.
        # Existing InventoryAgent decides whether this is an eligible degraded
        # fallback; it never becomes confirmed database stock by this translation.
        result = result.model_copy(update={'products':[p.model_copy(update={
            'stock':rows[p.product_id].stock}) for p in result.products]})
        record_ranked_candidates(result.products)
        return result


class _InventoryQuery:
    def __init__(self, query): self.query = query
    async def get_batch_stock_details(self, ids):
        result = await self.query.get_batch_stock_details(ids)
        if result is None:
            _record('INVENTORY_QUERY', False)
            raise WorkflowRuntimeError('INVENTORY_QUERY_UNAVAILABLE', 'INVENTORY')
        _record('INVENTORY_QUERY', True)
        return result


class WorkflowRuntime:
    def __init__(self, workflow, config): self.workflow, self.config = workflow, config
    async def execute(self, request):
        response, _ = await self.execute_with_evidence(request)
        return response
    async def execute_with_evidence(self, request):
        evidence = {'intent':None,'plan_steps':[],'stages':{},'degraded_stages':[]}
        token = _scope.set(evidence)
        try:
            response = await self.workflow.execute(request)
            return response, self._safe_evidence(evidence)
        except WorkflowError as exc:
            failure = evidence.get('failure')
            if failure is not None and self.config.mode == 'REALISTIC_FULL':
                raise WorkflowRuntimeError(**failure, evidence=self._safe_evidence(evidence)) from exc
            stage = {'PRODUCT_AGENT_FAILED':'PRODUCT','INVENTORY_AGENT_FAILED':'INVENTORY',
                     'MARKETING_AGENT_FAILED':'MARKETING'}.get(exc.cause_code,exc.stage)
            raise WorkflowRuntimeError(exc.code,stage,evidence=self._safe_evidence(evidence),cause_code=exc.cause_code) from exc
        except Exception as exc:
            # Retain original cause; NEVER substitute products or success.
            raise WorkflowRuntimeError('RUNTIME_EXECUTION_FAILED','RUNTIME',
                evidence=self._safe_evidence(evidence), cause_code='UNEXPECTED_EXECUTION_ERROR') from exc
        finally:
            _scope.reset(token)
    @staticmethod
    def _safe_evidence(evidence):
        intent = evidence['intent']
        return {'intent': intent.model_dump(mode='json',exclude={
            'raw_query','effective_query','clarification_question'}) if intent is not None else None,
            'plan_steps':list(evidence['plan_steps']),
            'stages':dict(evidence['stages']), 'degraded_stages':list(evidence['degraded_stages'])}


class WorkflowRuntimeFactory:
    def create(self, config: RuntimeConfig, *, product_query=None, inventory_query=None,
               marketing_agent=None, query_agent=None, planner_agent=None,
               inventory_agent=None) -> WorkflowRuntime:
        if not isinstance(config,RuntimeConfig):
            raise WorkflowRuntimeError('RUNTIME_CONFIG_INVALID','FACTORY')
        try:
            config = RuntimeConfig.model_validate(config.model_dump())
        except ValidationError as exc:
            raise WorkflowRuntimeError('RUNTIME_CONFIG_INVALID','FACTORY') from exc
        if config.mode != 'REALISTIC_FULL' and inventory_agent is not None:
            raise WorkflowRuntimeError('RUNTIME_DEPENDENCY_INVALID', 'FACTORY',
                                       cause_code='FULL_MODE_REQUIRED')
        if config.mode == 'REALISTIC_FULL':
            from services.real_product_adapter import RealProductAdapter
            from services.real_inventory_adapter import RealInventoryAdapter
            from services.real_marketing_adapter import RealMarketingAdapter
            from agents.user_query_agent import UserQueryAgent
            from agents.planner_agent import PlannerAgent
            if any(port is None for port in (product_query, inventory_agent, marketing_agent)):
                raise WorkflowRuntimeError('RUNTIME_DEPENDENCY_MISSING', 'FACTORY',
                                           cause_code='REALISTIC_FULL_DEPENDENCIES_REQUIRED')
            if inventory_query is not None:
                raise WorkflowRuntimeError('RUNTIME_DEPENDENCY_INVALID', 'FACTORY',
                                           cause_code='INVENTORY_AGENT_REQUIRED')
            if any(port is not None and not callable(getattr(port, 'run', None))
                   for port in (query_agent, planner_agent)):
                raise WorkflowRuntimeError('RUNTIME_DEPENDENCY_INVALID', 'FACTORY',
                                           cause_code='AGENT_RUN_REQUIRED')
            product = RealProductAdapter(product_query, _Ranking() if config.enable_ranking else None)
            inventory = RealInventoryAdapter(inventory_agent)
            marketing = RealMarketingAdapter(marketing_agent)
            query_agent = query_agent if query_agent is not None else UserQueryAgent()
            planner_agent = planner_agent if planner_agent is not None else PlannerAgent()
        elif config.mode == 'REALISTIC':
            dependencies = ((product_query,'search_products'),(inventory_query,'get_batch_stock_details'),
                            (marketing_agent,'run'))
            if any(port is None for port,_ in dependencies):
                raise WorkflowRuntimeError('RUNTIME_DEPENDENCY_MISSING','FACTORY')
            if any(not callable(getattr(port,method,None)) for port,method in dependencies):
                raise WorkflowRuntimeError('RUNTIME_DEPENDENCY_INVALID','FACTORY')
            from agents.user_query_agent import UserQueryAgent
            from agents.planner_agent import PlannerAgent
            from agents.inventory_agent import InventoryAgent
            query_agent = query_agent if query_agent is not None else UserQueryAgent()
            planner_agent = planner_agent if planner_agent is not None else PlannerAgent()
            product = _QueriedProductPort(product_query,_Ranking() if config.enable_ranking else None)
            inventory = InventoryAgent(inventory_query_service=_InventoryQuery(inventory_query))
            marketing = marketing_agent
        else:
            if any(port is not None for port in (product_query,inventory_query,marketing_agent)):
                raise WorkflowRuntimeError('DEMO_BUSINESS_DEPENDENCY_REJECTED','FACTORY')
            from scripts.run_workflow_demo import offline_dependencies
            dependencies = offline_dependencies()
            query_agent = query_agent if query_agent is not None else dependencies['query_agent']
            planner_agent = planner_agent if planner_agent is not None else dependencies['planner_agent']
            try:
                catalog = ProductCatalogAdapter()
            except ProductCatalogError as exc:
                raise WorkflowRuntimeError('DEMO_CATALOG_INVALID','FACTORY') from exc
            product = WorkflowCatalogAgentAdapter(_intent,
                _Retrieval(ProductRetrievalService(catalog)),
                _Ranking() if config.enable_ranking else None, enable_ranking=config.enable_ranking)
            inventory, marketing = dependencies['inventory_agent'],dependencies['marketing_agent']
        graph = QueryGraphExecutor(mode='business',product_agent=_AgentPort(product,'PRODUCT'),
            inventory_agent=_AgentPort(inventory,'INVENTORY'),marketing_agent=_AgentPort(marketing,'MARKETING'))
        service = QueryWorkflowService(query_agent=_AgentPort(query_agent,'QUERY'),
            planner_agent=_AgentPort(planner_agent,'PLANNER'),graph_executor=graph,
            enable_plan_guard=config.enable_plan_guard, enable_response_guard=config.enable_response_guard,
            execution_observer=_Observer())
        return WorkflowRuntime(service,config)
