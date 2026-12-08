from __future__ import annotations

from evaluation.benchmark_utils import load_benchmark, mean
from evaluation.evaluators.base import BaseEvaluator
from evaluation.models import CaseResult, SuiteResult
from scripts.diagnose_llm_timeout_retry import POLICIES, run_case
from services.inventory_query_service import InventoryQueryService


class _MCP:
    def __init__(self, available=True, partial=False): self.available, self.partial = available, partial
    async def call_tool(self, name, arguments):
        if not self.available: return None
        stocks = {key: (None if self.partial and key == "P002" else 10) for key in arguments["product_ids"]}
        return {"stocks": stocks}


class _Redis:
    def __init__(self, available=True): self.available = available
    async def get_batch_stock(self, ids):
        if not self.available: raise ConnectionError("isolated Redis unavailable")
        return {key: 7 for key in ids}


def expected_attempts(scenario: str) -> int:
    return 1 if scenario in {"401", "403", "400", "normal", "normal_slow_2"} else 2


class RobustnessBenchmarkEvaluator(BaseEvaluator):
    suite_name = "robustness"

    async def _evaluate(self, **kwargs) -> SuiteResult:
        metadata, cases = load_benchmark("robustness_benchmark.json", self.config)
        results = []
        for case in cases:
            scenario = case["scenario"]
            if scenario in {"mcp_failure", "redis_failure", "mcp_redis_failure", "missing_key", "partial_miss"}:
                mcp_ok = scenario not in {"mcp_failure", "mcp_redis_failure"}
                redis_ok = scenario not in {"redis_failure", "mcp_redis_failure"}
                partial = scenario in {"missing_key", "partial_miss"}
                service = InventoryQueryService(mcp_client=_MCP(mcp_ok, partial), redis_service=_Redis(redis_ok), mcp_enabled=True)
                actual = await service.get_batch_stock(["P001", "P002"])
                if scenario == "mcp_failure": expected_ok = actual == {"P001": 7, "P002": 7}
                elif scenario == "mcp_redis_failure": expected_ok = actual is None
                elif partial: expected_ok = actual == {"P001": 10, "P002": None}
                else: expected_ok = actual == {"P001": 10, "P002": 10}
                metrics = {"failure_classification_accuracy": 1.0, "retry_policy_accuracy": 1.0, "fallback_success_rate": float(expected_ok), "recovery_success_rate": float(expected_ok), "failure_latency_ms": 0.0}
                actual_payload = actual
            else:
                record = await run_case(POLICIES["B"], scenario)
                expected_success = scenario in {"normal", "normal_slow_2", "429_recover", "500_recover"}
                attempts_ok = record["http_attempts"] == expected_attempts(scenario)
                outcome_ok = record["success"] == expected_success
                classification_ok = bool(record["success"] or record["error_type"])
                metrics = {"failure_classification_accuracy": float(classification_ok), "retry_policy_accuracy": float(attempts_ok), "fallback_success_rate": float(not record["success"] and record["fallback"] is not None or record["success"]), "recovery_success_rate": float(outcome_ok), "failure_latency_ms": record["latency_ms"]}
                actual_payload = record
                expected_ok = attempts_ok and outcome_ok and classification_ok
            results.append(CaseResult(case["id"], self.suite_name, expected_ok, metrics, {"scenario": scenario}, actual_payload,
                None if expected_ok else "故障分类、重试次数、降级或恢复行为不符合策略B"))
        suite = SuiteResult(self.suite_name, results)
        for key in ("failure_classification_accuracy", "retry_policy_accuracy", "fallback_success_rate", "recovery_success_rate"): suite.metrics[key] = mean([r.metrics[key] for r in results])
        suite.metrics["failure_latency_ms_mean"] = mean([r.metrics["failure_latency_ms"] for r in results])
        suite.metrics["dataset_version"] = metadata["version"]
        return suite
