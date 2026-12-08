"""Offline Stage 6.1 CLI: real Query/Planner/Graph, synthetic business ports.

No production Agent construction, storage clients, persistence or API wiring.
run_demo accepts every Agent as a dependency; the CLI composition root supplies
pure Query/Planner Agents and explicitly labelled, deterministic demo ports.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pydantic import ValidationError

from models.schemas import AgentResult, Product, ProductRecResult, InventoryResult, MarketingCopyResult, StockState
from models.workflow_request import WorkflowRequest
from orchestrator.query_graph_executor import QueryGraphExecutor
from services.query_workflow_service import QueryWorkflowService, WorkflowError


class _TracePort:
    """Observe an injected port exactly once; never retry or fabricate success."""
    def __init__(self, port, stage, trace):
        self.port, self.stage, self.trace = port, stage, trace

    async def run(self, **kwargs):
        event = {'node': self.stage, 'status': 'START'}
        self.trace['nodes'].append(event)
        try:
            result = await self.port.run(**kwargs)
        except Exception:
            event['status'] = 'FAILED'
            raise  # Preserve the exception for the existing Workflow boundary.
        if not isinstance(result, AgentResult):
            event['status'] = 'FAILED'
            return result  # Existing runtime validates the result contract.
        event['status'] = 'SUCCESS' if result.success else 'FAILED'
        if result.error_code:
            event['error_code'] = result.error_code
        if result.success and self.stage in ('QUERY', 'PLANNER'):
            key = 'intent' if self.stage == 'QUERY' else 'execution_plan'
            value = result.data.get(key)
            if hasattr(value, 'model_dump'):
                self.trace[key] = value.model_dump(mode='json')
        return result


class _TraceGraph:
    def __init__(self, executor, trace):
        self.executor, self.trace = executor, trace

    async def execute(self, plan, *, context):
        state = await self.executor.execute(plan, context=context)
        self.trace['completed_steps'] = list(state.completed_steps)
        self.trace['graph_error'] = state.error
        return state


async def run_demo(message: str, *, query_agent, planner_agent, product_agent,
                   inventory_agent, marketing_agent, top_k: int = 3) -> dict:
    """Dependency-injected one-request demo. No Memory/Exposure writer injected."""
    trace = {'intent': None, 'execution_plan': None, 'nodes': [], 'completed_steps': []}
    report = {'mode': 'isolated_demo', 'business_evidence': 'caller_injected_ports',
              'status': 'failure', 'success': False, 'trace': trace, 'response': None}
    try:
        request = WorkflowRequest(message=message, top_k=top_k)
    except ValidationError:
        return {**report, 'error_code': 'QUERY_ERROR', 'cause_code': 'WORKFLOW_REQUEST_INVALID'}
    # Only framework/service composition, never concrete production Agents.
    executor = QueryGraphExecutor(mode='business',
        product_agent=_TracePort(product_agent, 'PRODUCT_RETRIEVAL', trace),
        inventory_agent=_TracePort(inventory_agent, 'INVENTORY_CHECK', trace),
        marketing_agent=_TracePort(marketing_agent, 'MARKETING_GENERATION', trace))
    workflow = QueryWorkflowService(
        query_agent=_TracePort(query_agent, 'QUERY', trace),
        planner_agent=_TracePort(planner_agent, 'PLANNER', trace),
        graph_executor=_TraceGraph(executor, trace))
    try:
        response = await workflow.execute(request)
    except WorkflowError as exc:
        if exc.code == 'WORKFLOW_NEEDS_CLARIFICATION':
            return {**report, 'status': 'clarification', 'error_code': 'QUERY_ERROR',
                    'cause_code': exc.cause_code, 'clarification_question': exc.clarification_question}
        category = ('QUERY_ERROR' if exc.stage == 'QUERY' else
                    'PLANNER_ERROR' if exc.stage == 'PLAN' else
                    'AGENT_ERROR' if exc.cause_code in {
                        'PRODUCT_AGENT_FAILED', 'INVENTORY_AGENT_FAILED', 'MARKETING_AGENT_FAILED'} else
                    'WORKFLOW_ERROR')
        return {**report, 'error_code': category, 'workflow_code': exc.code, 'cause_code': exc.cause_code}
    return {**report, 'status': 'success', 'success': True,
            'response': response.model_dump(mode='json')}


class _DemoProductPort:
    """Tiny synthetic fixture, not production retrieval, RAG or ranking."""
    def __init__(self, query_port):
        self.query_port = query_port

    async def run(self, **kwargs):
        intent = self.query_port.intent
        rows = [
            Product(product_id='DEMO_PHONE', name='演示拍照手机（合成数据）', category='手机',
                    brand='Demo', price=3000, stock=2, tags=['拍照'], score=1),
            Product(product_id='DEMO_APPLE', name='演示 Apple 手机（非真实商品）', category='手机',
                    brand='Apple', price=4500, stock=2, score=1),
            Product(product_id='DEMO_AUDIO', name='演示耳机（合成数据）', category='耳机',
                    brand='Demo', price=300, stock=2, score=1),
        ]
        # Select fixture rows from validated intent; no regex/alias/parser copy.
        rows = [p for p in rows if
                (not intent.categories or p.category in intent.categories)
                and (not intent.brands or p.brand.casefold() in {b.casefold() for b in intent.brands})
                and p.brand.casefold() not in {b.casefold() for b in intent.excluded_brands}
                and (intent.price_min is None or p.price >= intent.price_min)
                and (intent.price_max is None or p.price <= intent.price_max)]
        return ProductRecResult(products=rows[:kwargs.get('num_items', 3)])


class _DemoInventoryPort:
    async def run(self, *, products):
        return InventoryResult(degraded=True, available_products=[p.product_id for p in products],
            stock_states={p.product_id: StockState(stock=p.stock, status='degraded_in_stock',
                                                  source='product_stock') for p in products})


class _DemoMarketingPort:
    async def run(self, *, products, user_profile):
        return MarketingCopyResult(copies=[{'product_id': p.product_id,
            'copy': f'离线演示：{p.name}，示例价格 {p.price} 元。非真实销售文案。'} for p in products])


class _RememberDemoIntent:
    """Request-local fixture bridge, not user/session Memory."""
    def __init__(self, agent):
        self.agent, self.intent = agent, None

    async def run(self, **kwargs):
        result = await self.agent.run(**kwargs)
        if result.success:
            self.intent = result.data.get('intent')
        return result


def offline_dependencies(*, mode='mock', retrieval=None):
    # These two existing Agents are pure parsing/planning, not production
    # business Agents. All business abilities remain synthetic injected ports.
    from agents.user_query_agent import UserQueryAgent
    from agents.planner_agent import PlannerAgent
    from services.query_parser import QueryParser
    from services.query_planner import QueryPlanner
    query = _RememberDemoIntent(UserQueryAgent(parser=QueryParser()))
    if mode == 'catalog':
        from services.workflow_catalog_adapter import WorkflowCatalogAgentAdapter
        product = WorkflowCatalogAgentAdapter(lambda: query.intent, retrieval)
    elif mode == 'mock':
        product = _DemoProductPort(query)
    else:
        raise ValueError('WORKFLOW_PRODUCT_MODE_UNSUPPORTED')
    return dict(query_agent=query, planner_agent=PlannerAgent(planner=QueryPlanner()),
                product_agent=product, inventory_agent=_DemoInventoryPort(),
                marketing_agent=_DemoMarketingPort())


def main(argv=None):
    parser = argparse.ArgumentParser(description='离线 Workflow Demo（合成商品，无生产调用）')
    parser.add_argument('--query', required=True, help='自然语言需求，最多 2000 字符')
    parser.add_argument('--top-k', type=int, default=3)
    args = parser.parse_args(argv)
    output = asyncio.run(run_demo(args.query, top_k=args.top_k, **offline_dependencies()))
    output['business_evidence'] = 'synthetic_offline_fixtures_only'
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return {'success': 0, 'clarification': 2, 'failure': 1}[output['status']]


if __name__ == '__main__':
    raise SystemExit(main())
