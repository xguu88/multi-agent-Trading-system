"""Order Agent that places confirmed purchases exclusively through MCP."""

from __future__ import annotations

from typing import Any

from pydantic import Field, ValidationError

from config import get_settings
from models.schemas import AgentResult
from services.mcp_client import MCPClient, get_shared_mcp_client
from models.tool_schemas import PlaceOrderRequest, PlaceOrderResponse, OrderStatusResponse
from services.llm_validation import OutputError

from .base_agent import BaseAgent


class OrderAgentResult(AgentResult):
    agent_name: str = "order"
    order: dict[str, Any] | None = None
    data: dict[str, Any] = Field(default_factory=dict)


class OrderAgent(BaseAgent):
    def __init__(self, mcp_client: MCPClient | None = None) -> None:
        settings = get_settings()
        super().__init__(name="order", timeout=settings.mcp_timeout, max_retries=1)
        self.mcp_client = mcp_client or get_shared_mcp_client()

    async def _execute(self, **kwargs: Any) -> OrderAgentResult:
        request = kwargs.get("order_request") or kwargs
        user_id = request.get("user_id", "")
        product_id = request.get("product_id", "")
        quantity = request.get("quantity", 0)
        try:
            arguments = PlaceOrderRequest(user_id=user_id, product_id=product_id,
                quantity=quantity, idempotency_key=request.get("idempotency_key")).model_dump()
        except ValidationError:
            return OrderAgentResult(success=False, error_code="ORDER_INVALID_ARGUMENTS",
                                    error="订单参数或Idempotency-Key非法")

        response = await self.mcp_client.call_tool(
            "place_order",
            arguments,
        )
        order = self._extract_order(response)
        if order is None:
            order = MCPClient._order_outcome(arguments, "UNKNOWN")
        if order is not None:
            order = PlaceOrderResponse.model_validate(order).model_dump(exclude_none=True)
            if order["product_id"] != product_id or order["quantity"] != quantity:
                raise OutputError("MCP_BUSINESS_ERROR", "order result does not match requested product/quantity")
        success = bool(order and order.get("status") == "SUCCESS")
        error = None if success else (order or {}).get("error", "MCP订单调用失败")
        return OrderAgentResult(
            success=success,
            error=error,
            order=order,
            data={"order": order} if order is not None else {},
            confidence=1.0 if success else 0.0,
            degraded=bool(order and order.get("status") == "UNKNOWN"),
            error_code=(order or {}).get("error_code"),
        )

    def _fallback(self, latency_ms, exc):
        # Once dispatch may have happened, validation/transport errors cannot prove rollback.
        return OrderAgentResult(success=False, degraded=True, latency_ms=latency_ms,
            error="订单执行结果未知", error_code="ORDER_OUTCOME_UNKNOWN")

    async def get_status(self, user_id, idempotency_key):
        response = await self.mcp_client.call_tool("get_order_status", {
            "user_id": user_id, "idempotency_key": idempotency_key})
        if response is None:
            return OrderStatusResponse(status="UNKNOWN", error_code="ORDER_STATUS_UNAVAILABLE")
        return OrderStatusResponse.model_validate(response)

    @staticmethod
    def _extract_order(response: Any) -> dict[str, Any] | None:
        if not isinstance(response, dict):
            return None
        if isinstance(response.get("result"), dict):
            return response["result"]
        if isinstance(response.get("order"), dict):
            return response["order"]
        return response
