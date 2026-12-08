import asyncio

from evaluation.evaluators.tool_call_evaluator import ToolCallEvaluator, select_tool


def test_tool_evaluator_matches_tool_and_structured_arguments():
    assert select_tool("购买2件P001") == (
        "place_order", {"user_id": "eval-user", "product_id": "P001", "quantity": 2}
    )
    result = asyncio.run(ToolCallEvaluator().evaluate())
    assert result.status == "PASS"
    assert result.metrics["tool_selection_accuracy"] == 1.0
    assert result.metrics["argument_accuracy"] == 1.0
