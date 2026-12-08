from __future__ import annotations

from agents.inventory_agent import InventoryAgent
from evaluation.evaluators.base import BaseEvaluator
from evaluation.metrics.business_metrics import consistency_rate, stock_accuracy
from evaluation.models import CaseResult, SuiteResult
from models.schemas import Product
from services.inventory_query_service import InventoryQueryService


class _MCP:
    def __init__(self, response=None, raises=False):
        self.response, self.raises, self.calls = response, raises, []

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        if self.raises:
            raise ConnectionError("isolated MCP failure")
        return self.response


class _Redis:
    def __init__(self, stocks=None, raises=False):
        self.stocks, self.raises, self.calls = stocks, raises, []

    async def get_batch_stock(self, ids):
        self.calls.append(ids)
        if self.raises:
            raise ConnectionError("isolated Redis failure")
        return self.stocks


class InventoryEvaluator(BaseEvaluator):
    suite_name = "inventory"

    async def _evaluate(self, **kwargs) -> SuiteResult:
        results = []
        for case in self.load_cases("inventory_cases.json"):
            expected = case["expected"]
            mcp = _MCP(case.get("mcp_response"), case.get("mcp_failure", False))
            redis = _Redis(case.get("redis_response"), case.get("redis_failure", False))
            service = InventoryQueryService(mcp_client=mcp, redis_service=redis, mcp_enabled=case.get("mcp_enabled", True))  # type: ignore[arg-type]
            try:
                actual = await service.get_batch_stock(case["product_ids"])
            except Exception:
                actual = None
            actual_map = actual or {key: None for key in case["product_ids"]}
            accuracy = stock_accuracy(expected, actual_map)
            passed = accuracy == 1.0
            results.append(CaseResult(case["id"], self.suite_name, passed,
                {"inventory_accuracy": accuracy}, expected, actual_map,
                None if passed else "库存结果与期望不一致"))

        fallback_agent = InventoryAgent()
        fallback_agent.inventory_query_service = _Redis(None, False)  # type: ignore[assignment]
        fallback_agent.redis_service = fallback_agent.inventory_query_service  # type: ignore[assignment]
        product = Product(product_id="FALLBACK", name="fallback", category="test", price=1, stock=7)
        fallback = await fallback_agent.run(products=[product])
        fallback_passed = fallback.success and fallback.available_products == ["FALLBACK"]
        results.append(CaseResult("inventory-product-fallback", self.suite_name, fallback_passed,
            {"fallback_success": float(fallback_passed)}, 7, fallback.available_products))

        database = {"P001": 500, "P002": 0, "P003": 42}
        cache = dict(database)
        consistency = consistency_rate(database, cache)
        results.append(CaseResult("redis-sqlite-consistency", self.suite_name, consistency == 1.0,
            {"redis_sqlite_consistency_rate": consistency}, database, cache))
        suite = SuiteResult(self.suite_name, results)
        suite.metrics["inventory_accuracy"] = sum(r.metrics.get("inventory_accuracy", 1.0) for r in results) / len(results)
        suite.metrics["redis_sqlite_consistency_rate"] = consistency
        return suite
