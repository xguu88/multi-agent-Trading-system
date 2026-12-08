from __future__ import annotations

import asyncio
import uuid

from evaluation.benchmark_utils import load_benchmark, mean
from evaluation.evaluators.base import BaseEvaluator
from evaluation.models import CaseResult, SuiteResult
from models.schemas import Product
from services.database import DatabaseService
from services.order_service import OrderService


class _Sync:
    def __init__(self, succeeds=True):
        self.succeeds, self.values = succeeds, {}

    async def sync_product_stock(self, product_id, stock):
        if not self.succeeds: return False
        self.values[product_id] = stock
        return True


class OrderBenchmarkEvaluator(BaseEvaluator):
    suite_name = "order"

    async def _run_case(self, case):
        filename = f".final-order-{uuid.uuid4().hex}.db"
        path = self.config.reports_dir / filename
        database = DatabaseService(f"sqlite+aiosqlite:///./evaluation_reports/{filename}")
        sync = _Sync(not case.get("redis_failure", False))
        try:
            await database.create_tables()
            if case.get("seed_product", True):
                await database.seed_products([Product(product_id="P001", name="Benchmark", category="test", price=1, stock=case.get("initial_stock", 10))], allow_demo_seed=True)
            service = OrderService(database, sync)  # type: ignore[arg-type]
            if case.get("concurrency"):
                outputs = await asyncio.gather(*[service.create_order("eval-user", "P001", case["quantity"], f"benchmark-{case['id']}-{i}") for i in range(case["concurrency"])])
                success_count = sum(item["status"] == "SUCCESS" for item in outputs)
                actual = {"outputs": outputs, "success_count": success_count}
                status_ok = success_count == case["expected_success_count"]
            else:
                output = await service.create_order(case.get("user_id", "eval-user"), case.get("product_id", "P001"), case["quantity"], f"benchmark-{case['id']}")
                actual = output
                status_ok = output["status"] == case["expected_status"] and (not case.get("expected_error") or case["expected_error"] in output.get("error", ""))
            inventory = await database.get_inventory("P001")
            stock = inventory.stock if inventory else None
            stock_ok = stock == case["expected_stock"] if case.get("seed_product", True) else stock is None
            redis_ok = stock is None or sync.values.get("P001", stock) == stock
            rollback_ok = case["kind"] != "rollback" or stock == case["initial_stock"]
            oversell_ok = case["kind"] != "oversell" or (stock == 0 and actual["success_count"] == case["initial_stock"])
            metrics = {
                "order_success_accuracy": float(status_ok), "inventory_deduction_accuracy": float(stock_ok),
                "transaction_consistency_rate": float(status_ok and stock_ok), "rollback_success_rate": float(rollback_ok),
                "redis_sqlite_consistency_rate": float(redis_ok), "oversell_prevention_rate": float(oversell_ok),
            }
            return actual | {"final_stock": stock}, metrics
        finally:
            await database.close()
            path.unlink(missing_ok=True)

    async def _evaluate(self, **kwargs) -> SuiteResult:
        self.config.reports_dir.mkdir(parents=True, exist_ok=True)
        metadata, cases = load_benchmark("order_benchmark.json", self.config)
        results = []
        for case in cases:
            actual, metrics = await self._run_case(case)
            passed = metrics["transaction_consistency_rate"] == 1.0 and metrics["redis_sqlite_consistency_rate"] == 1.0 and metrics["rollback_success_rate"] == 1.0 and metrics["oversell_prevention_rate"] == 1.0
            results.append(CaseResult(case["id"], self.suite_name, passed, metrics, case, actual,
                None if passed else "订单状态、扣库存、回滚或防超卖不符合期望"))
        suite = SuiteResult(self.suite_name, results)
        for key in results[0].metrics: suite.metrics[key] = mean([r.metrics[key] for r in results])
        suite.metrics["dataset_version"] = metadata["version"]
        return suite
