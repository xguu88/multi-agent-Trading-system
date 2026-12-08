from __future__ import annotations

from evaluation.benchmark_utils import load_benchmark, mean
from evaluation.evaluators.base import BaseEvaluator
from evaluation.models import CaseResult, SuiteResult
from services.inventory_query_service import InventoryQueryService


class _MCP:
    def __init__(self, response=None, unavailable=False):
        self.response, self.unavailable = response, unavailable

    async def call_tool(self, name, arguments):
        return None if self.unavailable else self.response


class _Redis:
    def __init__(self, response=None, raises=False):
        self.response, self.raises = response, raises

    async def get_batch_stock(self, product_ids):
        if self.raises:
            raise ConnectionError("isolated Redis failure")
        return self.response


class InventoryBenchmarkEvaluator(BaseEvaluator):
    suite_name = "inventory"

    async def _evaluate(self, **kwargs) -> SuiteResult:
        metadata, cases = load_benchmark("inventory_benchmark.json", self.config)
        results = []
        for case in cases:
            service = InventoryQueryService(
                mcp_client=_MCP(case.get("mcp_response"), case.get("mcp_failure", False)),
                redis_service=_Redis(case.get("redis_response"), case.get("redis_failure", False)),
                mcp_enabled=True,
            )
            actual = await service.get_batch_stock(case["product_ids"])
            accuracy = float(actual == case["expected"])
            fallback = float(case["path"] not in {"redis_fallback"} or actual == case["expected"])
            results.append(CaseResult(case["id"], self.suite_name, accuracy == 1.0,
                {"inventory_value_accuracy": accuracy, "fallback_success_rate": fallback}, case["expected"], actual,
                None if accuracy else f"{case['path']} 路径库存值不一致"))
        suite = SuiteResult(self.suite_name, results)
        for key in results[0].metrics: suite.metrics[key] = mean([r.metrics[key] for r in results])
        suite.metrics["dataset_version"] = metadata["version"]
        return suite
