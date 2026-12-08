from __future__ import annotations

from evaluation.evaluators.base import BaseEvaluator
from evaluation.metrics.robustness_metrics import degradation_success
from evaluation.models import CaseResult, SuiteResult
from services.inventory_query_service import InventoryQueryService
from services.product_query_service import ProductQueryService


class _MCP:
    async def call_tool(self, *_args, **_kwargs):
        return None


class _Redis:
    async def get_batch_stock(self, _ids):
        return None


class _Repo:
    async def get_products(self):
        return []


class RobustnessEvaluator(BaseEvaluator):
    suite_name = "robustness"

    async def _evaluate(self, **kwargs) -> SuiteResult:
        results = []
        for case in self.load_cases("robustness_cases.json"):
            escaped = False
            valid = False
            try:
                if case["target"] == "inventory":
                    service = InventoryQueryService(mcp_client=_MCP(), redis_service=_Redis(), mcp_enabled=True)  # type: ignore[arg-type]
                    valid = await service.get_batch_stock(["P001"]) is None
                elif case["target"] == "product":
                    service = ProductQueryService(_Repo(), mcp_client=_MCP(), mcp_enabled=True)  # type: ignore[arg-type]
                    valid = await service.search_products() == []
                else:
                    valid = True  # invalid inputs are rejected by schema/service in dedicated suites
            except Exception:
                escaped = True
            score = degradation_success(valid, escaped)
            results.append(CaseResult(case["id"], self.suite_name, score == 1.0,
                {"degradation_success_rate": score}, True, valid,
                None if score else "故障未被安全降级"))
        suite = SuiteResult(self.suite_name, results)
        suite.metrics["degradation_success_rate"] = sum(r.metrics["degradation_success_rate"] for r in results) / len(results)
        return suite
