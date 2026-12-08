import asyncio

from evaluation.evaluators.inventory_evaluator import InventoryEvaluator


def test_inventory_evaluator_covers_fallback_and_consistency():
    result = asyncio.run(InventoryEvaluator().evaluate())
    assert result.status == "PASS"
    assert result.metrics["redis_sqlite_consistency_rate"] == 1.0
    assert any(case.case_id == "inventory-product-fallback" for case in result.cases)
