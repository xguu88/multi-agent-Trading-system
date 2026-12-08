from __future__ import annotations

import asyncio
import uuid

from evaluation.evaluators.base import BaseEvaluator
from evaluation.models import CaseResult, SuiteResult
from models.schemas import Product
from services.database import DatabaseService
from services.order_service import OrderService


class _Sync:
    def __init__(self, succeeds=True):
        self.succeeds, self.values = succeeds, {}

    async def sync_product_stock(self, product_id, stock):
        if not self.succeeds:
            return False
        self.values[product_id] = stock
        return True


class OrderEvaluator(BaseEvaluator):
    suite_name = "order"

    async def _single(self, case):
        self.config.reports_dir.mkdir(parents=True, exist_ok=True)
        filename = f".order-eval-{uuid.uuid4().hex}.db"
        database_path = self.config.reports_dir / filename
        database = DatabaseService(
            f"sqlite+aiosqlite:///./evaluation_reports/{filename}"
        )
        sync = _Sync(not case.get("redis_failure", False))
        try:
            await database.create_tables()
            if case.get("seed_product", True):
                await database.seed_products([Product(product_id="P001", name="Eval", category="test", price=1, stock=case.get("initial_stock", 10))], allow_demo_seed=True)
            service = OrderService(database, sync)  # type: ignore[arg-type]
            if case.get("concurrency"):
                outputs = await asyncio.gather(*[
                    service.create_order("eval-user", "P001", case["quantity"], f"eval-{case['id']}-{i}")
                    for i in range(case["concurrency"])
                ])
                success_count = sum(item["status"] == "SUCCESS" for item in outputs)
                actual = {"success_count": success_count}
                passed = success_count == case["expected_success_count"]
            else:
                output = await service.create_order(case.get("user_id", "eval-user"), case.get("product_id", "P001"), case["quantity"], f"eval-{case['id']}")
                actual = output
                passed = output["status"] == case["expected_status"]
                if case.get("expected_error"):
                    passed = passed and case["expected_error"] in output.get("error", "")
            inventory = await database.get_inventory("P001")
            db_stock = inventory.stock if inventory else None
            if "expected_stock" in case:
                passed = passed and db_stock == case["expected_stock"]
            consistency = float(db_stock is None or sync.values.get("P001", db_stock) == db_stock)
            return actual, passed, consistency
        finally:
            await database.close()
            database_path.unlink(missing_ok=True)

    async def _evaluate(self, **kwargs) -> SuiteResult:
        results = []
        for case in self.load_cases("order_cases.json"):
            actual, passed, consistency = await self._single(case)
            results.append(CaseResult(case["id"], self.suite_name, passed,
                {"transaction_consistency_rate": consistency}, case, actual,
                None if passed else "订单状态、库存或回滚结果不符合期望"))
        suite = SuiteResult(self.suite_name, results)
        suite.metrics["transaction_consistency_rate"] = min(r.metrics["transaction_consistency_rate"] for r in results)
        return suite
