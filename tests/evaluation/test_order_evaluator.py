import asyncio
from pathlib import Path

from evaluation.evaluators.order_evaluator import OrderEvaluator


def test_order_evaluator_uses_isolated_database_and_reports_legacy_contract_mismatch(monkeypatch):
    # Evaluator/dataset remain unchanged in Stage 2. Provision only its isolated
    # test schema, and explicitly expose its now-obsolete Redis rollback case.
    from services.database import DatabaseService
    create = DatabaseService.create_tables
    async def isolated_schema(self, **kwargs):
        return await create(self, **{**kwargs, 'include_inventory_outbox': True})
    monkeypatch.setattr(DatabaseService, 'create_tables', isolated_schema)
    database = Path("ecommerce.db")
    before = (database.stat().st_mtime_ns, database.stat().st_size) if database.exists() else None
    result = asyncio.run(OrderEvaluator().evaluate())
    after = (database.stat().st_mtime_ns, database.stat().st_size) if database.exists() else None
    assert result.status == "FAIL"
    assert [case.case_id for case in result.cases if not case.passed] == ['order-redis-rollback']
    changed = next(case for case in result.cases if case.case_id == 'order-redis-rollback')
    assert changed.actual['status'] == 'SUCCESS'
    assert result.metrics["transaction_consistency_rate"] == 1.0
    assert before == after
