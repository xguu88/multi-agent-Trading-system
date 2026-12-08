import asyncio

from evaluation.evaluators.graph_evaluator import GraphEvaluator
from orchestrator.graph import route_purchase


def test_graph_evaluation_does_not_change_production_routing():
    before = route_purchase({"order_request": {"confirm": False}})
    result = asyncio.run(GraphEvaluator().evaluate())
    after = route_purchase({"order_request": {"confirm": False}})
    assert before == after == "marketing_copy"
    assert result.status == "PASS"
    assert result.metrics["routing_accuracy"] == 1.0
