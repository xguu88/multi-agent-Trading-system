from __future__ import annotations

import re

from agents.order_agent import OrderAgent
from evaluation.evaluators.base import BaseEvaluator
from evaluation.metrics.tool_metrics import argument_accuracy, exact_match
from evaluation.models import CaseResult, SuiteResult
from mcp_server.server import health_check
from services.inventory_query_service import InventoryQueryService
from services.product_query_service import ProductQueryService


def select_tool(text: str) -> tuple[str | None, dict]:
    """Deterministic intent oracle for BFCL-style project tool cases."""
    product = re.search(r"P\d{3}", text, re.IGNORECASE)
    quantity = re.search(r"(?:买|购买|下单)\s*(\d+)", text)
    ids = re.findall(r"P\d{3}", text, re.IGNORECASE)
    if any(word in text for word in ("下单", "购买", "买")) and product:
        return "place_order", {
            "user_id": "eval-user", "product_id": product.group(0).upper(),
            "quantity": int(quantity.group(1)) if quantity else 1,
        }
    if any(word in text for word in ("库存", "有货")):
        if len(ids) > 1:
            return "get_inventory_batch_stock", {"product_ids": [value.upper() for value in ids]}
        if product:
            return "get_inventory_stock", {"product_id": product.group(0).upper()}
    if any(word in text for word in ("商品", "推荐", "搜索", "以内")):
        category = next((name for name in ("手机", "耳机", "平板") if name in text), None)
        price = re.search(r"(\d+(?:\.\d+)?)\s*(?:元)?以内", text)
        return "search_products", {"category": category, "max_price": float(price.group(1)) if price else None}
    if "健康" in text:
        return "health_check", {}
    return None, {}


class ToolCallEvaluator(BaseEvaluator):
    suite_name = "tools"

    async def _evaluate(self, **kwargs) -> SuiteResult:
        results = []
        for case in self.load_cases("tool_call_cases.json"):
            intended_tool, intended_arguments = select_tool(case["query"])
            expected_arguments = dict(case.get("expected_arguments", {}))
            if intended_tool == "place_order":
                intended_arguments = {**intended_arguments, "idempotency_key": f"evaluation-{case['id']}"}
                expected_arguments["idempotency_key"] = f"evaluation-{case['id']}"
            client = _RecordingMCP()
            execution_success = await self._execute_production_path(
                intended_tool, intended_arguments, client
            )
            actual_tool, actual_arguments = client.calls[-1] if client.calls else (None, {})
            tool_score = exact_match(case.get("expected_tool"), actual_tool)
            argument_score = argument_accuracy(expected_arguments, actual_arguments)
            unnecessary = float(case.get("expected_tool") is None and actual_tool is not None)
            passed = tool_score == 1.0 and argument_score == 1.0 and unnecessary == 0.0 and execution_success
            results.append(CaseResult(case["id"], self.suite_name, passed,
                {"tool_selection_accuracy": tool_score, "argument_accuracy": argument_score,
                 "execution_success": float(execution_success),
                 "unnecessary_tool_rate": unnecessary},
                {"tool": case.get("expected_tool"), "arguments": expected_arguments},
                {"tool": actual_tool, "arguments": actual_arguments}, None if passed else "生产调用路径的工具或参数不匹配"))
        suite = SuiteResult(self.suite_name, results)
        for key in ("tool_selection_accuracy", "argument_accuracy", "execution_success", "unnecessary_tool_rate"):
            suite.metrics[key] = sum(r.metrics[key] for r in results) / len(results)
        return suite

    @staticmethod
    async def _execute_production_path(tool, arguments, client) -> bool:
        if tool is None:
            return True
        if tool == "health_check":
            client.calls.append((tool, arguments))
            return (await health_check()).status == "ok"
        if tool == "get_inventory_stock":
            service = InventoryQueryService(mcp_client=client, mcp_enabled=True)
            return await service.get_stock(arguments["product_id"]) == 1
        if tool == "get_inventory_batch_stock":
            service = InventoryQueryService(mcp_client=client, mcp_enabled=True)
            return await service.get_batch_stock(arguments["product_ids"]) is not None
        if tool == "search_products":
            service = ProductQueryService(_Repository(), mcp_client=client, mcp_enabled=True)
            return await service.search_products(**arguments) == []
        if tool == "place_order":
            result = await OrderAgent(mcp_client=client).run(**arguments)
            return result.success
        return False


class _Repository:
    async def get_products(self): return []


class _RecordingMCP:
    def __init__(self): self.calls = []

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        if name == "get_inventory_stock": return {"product_id": arguments["product_id"], "stock": 1, "source": "redis"}
        if name == "get_inventory_batch_stock": return {"stocks": {key: 1 for key in arguments["product_ids"]}}
        if name == "search_products": return []
        if name == "place_order":
            return {"order_id": "EVAL", "status": "SUCCESS", "product_id": arguments["product_id"], "quantity": arguments["quantity"]}
        return None
