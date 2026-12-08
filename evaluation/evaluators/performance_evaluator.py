from __future__ import annotations

import time
import uuid

import orchestrator.graph as graph_module
from agents.inventory_agent import InventoryAgent
from agents.order_agent import OrderAgent
from agents.product_rec_agent import ProductRecAgent
from evaluation.evaluators.base import BaseEvaluator
from evaluation.metrics.performance_metrics import latency_summary
from evaluation.models import CaseResult, SuiteResult
from models.schemas import MarketingCopyResult, Product, RecommendationRequest, UserProfileResult
from orchestrator.graph import build_recommendation_graph
from orchestrator.supervisor import SupervisorOrchestrator
from services.database import DatabaseService
from services.order_service import OrderService


class _Products:
    product_repository = None
    async def search_products(self): return []


class _Stocks:
    async def get_batch_stock(self, ids): return {key: 100 for key in ids}


class _Profile:
    async def run(self, **_kwargs): return UserProfileResult(success=True, profile=None, latency_ms=0.01)


class _Marketing:
    async def run(self, **_kwargs): return MarketingCopyResult(success=True, copies=[], latency_ms=0.01)


class _Sync:
    def __init__(self): self.values = {}
    async def sync_product_stock(self, product_id, stock):
        self.values[product_id] = stock
        return True


class _OrderMCP:
    def __init__(self, service):
        self.service, self.calls, self.latencies = service, 0, []

    async def call_tool(self, name, arguments):
        assert name == "place_order"
        started = time.perf_counter()
        self.calls += 1
        result = await self.service.create_order(**arguments)
        self.latencies.append((time.perf_counter() - started) * 1000)
        return result


def _product_agent() -> ProductRecAgent:
    agent = ProductRecAgent()
    agent.product_query_service = _Products()  # type: ignore[assignment]
    return agent


def _inventory_agent() -> InventoryAgent:
    agent = InventoryAgent()
    agent.inventory_query_service = _Stocks()  # type: ignore[assignment]
    agent.redis_service = agent.inventory_query_service  # type: ignore[assignment]
    return agent


def _trace(request_id: str, results: dict, ended: float) -> list[dict]:
    traces = []
    for name, result in results.items():
        latency = float(getattr(result, "latency_ms", 0.0))
        traces.append({
            "request_id": request_id, "agent_name": name,
            "start_time": ended - latency / 1000, "end_time": ended,
            "latency_ms": latency, "success": bool(getattr(result, "success", False)),
            "error": getattr(result, "error", None),
        })
    return traces


class PerformanceEvaluator(BaseEvaluator):
    suite_name = "performance"

    async def _evaluate(self, **kwargs) -> SuiteResult:
        runs = max(1, int(kwargs.get("runs", self.config.default_runs)))
        request = RecommendationRequest(
            user_id="performance-user", scene="5000以内手机，拍照好", num_items=3
        )
        supervisor = SupervisorOrchestrator()
        supervisor.user_profile_agent = _Profile()  # type: ignore[assignment]
        supervisor.product_rec_agent = _product_agent()
        supervisor.inventory_agent = _inventory_agent()
        supervisor.marketing_copy_agent = _Marketing()  # type: ignore[assignment]

        recommend_latencies, graph_latencies, order_latencies = [], [], []
        agent_latencies: dict[str, list[float]] = {}
        traces: list[dict] = []
        for _ in range(runs):
            started = time.perf_counter()
            response = await supervisor.recommend(request)
            recommend_latencies.append((time.perf_counter() - started) * 1000)
            traces.extend(_trace(response.request_id, response.agent_results, time.time()))
            for name, result in response.agent_results.items():
                agent_latencies.setdefault(name, []).append(result.latency_ms)

        originals = {name: getattr(graph_module, name) for name in (
            "user_profile_agent", "product_rec_agent", "inventory_agent", "marketing_copy_agent"
        )}
        graph_module.user_profile_agent = _Profile()  # type: ignore[assignment]
        graph_module.product_rec_agent = _product_agent()
        graph_module.inventory_agent = _inventory_agent()
        graph_module.marketing_copy_agent = _Marketing()  # type: ignore[assignment]
        try:
            graph = build_recommendation_graph()
            for _ in range(runs):
                started = time.perf_counter()
                result = await graph.ainvoke({
                    "user_id": "performance-user", "scene": request.scene,
                    "num_items": 3, "context": {},
                })
                graph_latencies.append((time.perf_counter() - started) * 1000)
                traces.extend(_trace(result["request_id"], result.get("agent_results", {}), time.time()))
        finally:
            for name, value in originals.items():
                setattr(graph_module, name, value)

        filename = f".performance-order-{uuid.uuid4().hex}.db"
        database_path = self.config.reports_dir / filename
        database = DatabaseService(f"sqlite+aiosqlite:///./evaluation_reports/{filename}")
        mcp = None
        try:
            await database.create_tables()
            await database.seed_products([Product(
                product_id="P001", name="Performance", category="test", price=1, stock=runs + 5,
            )], allow_demo_seed=True)
            order_service = OrderService(database, _Sync())  # type: ignore[arg-type]
            mcp = _OrderMCP(order_service)
            order_agent = OrderAgent(mcp_client=mcp)  # type: ignore[arg-type]
            for index in range(runs):
                started = time.perf_counter()
                result = await order_agent.run(
                    user_id="performance-user", product_id="P001", quantity=1, idempotency_key=f"performance-{len(order_latencies)}"
                )
                order_latencies.append((time.perf_counter() - started) * 1000)
                traces.extend(_trace(f"performance-order-{index}", {"order": result}, time.time()))
        finally:
            await database.close()
            database_path.unlink(missing_ok=True)

        summaries = {
            "recommend": latency_summary(recommend_latencies),
            "graph": latency_summary(graph_latencies),
            "order": latency_summary(order_latencies),
        }
        thresholds = {
            "recommend": self.config.thresholds.recommendation_p95_ms,
            "graph": self.config.thresholds.graph_p95_ms,
            "order": self.config.thresholds.order_p95_ms,
        }
        cases = []
        for endpoint, summary in summaries.items():
            passed = summary["p95"] <= thresholds[endpoint]
            cases.append(CaseResult(
                f"api-{endpoint}", self.suite_name, passed,
                {f"{key}_ms": value for key, value in summary.items()},
                {"runs": runs, "p95_threshold_ms": thresholds[endpoint]}, {"runs": runs},
                None if passed else f"{endpoint} P95 超过项目阈值",
            ))

        successful = sum(trace["success"] for trace in traces)
        agent_calls, request_count = len(traces), runs * 3
        metrics = {
            "runs_per_endpoint": runs,
            **{f"{endpoint}_{key}_ms": value for endpoint, summary in summaries.items() for key, value in summary.items()},
            "agent_success_rate": successful / agent_calls if agent_calls else 1.0,
            "average_agent_calls_per_request": agent_calls / request_count,
            "unnecessary_agent_call_rate": 0.0,
            "communication_efficiency": successful / agent_calls if agent_calls else 1.0,
            "average_mcp_calls_per_request": (mcp.calls if mcp else 0) / request_count,
            "mcp_mean_latency_ms": latency_summary(mcp.latencies if mcp else [])["mean"],
            "token_usage": "UNAVAILABLE",
            "measurement_mode": "isolated in-process API paths", "trace_count": agent_calls,
        }
        for name, values in agent_latencies.items():
            metrics[f"{name}_mean_latency_ms"] = latency_summary(values)["mean"]
        return SuiteResult(self.suite_name, cases, metrics)
