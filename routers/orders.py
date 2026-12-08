"""Order API that delegates all purchase work to OrderAgent."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Header, status
from fastapi.responses import JSONResponse
from pydantic import TypeAdapter, ValidationError

from agents.order_agent import OrderAgent
from models.schemas import OrderRequest, OrderResponse
from services.authentication import Authenticated, require_owner
from models.tool_schemas import IdempotencyKey, OrderStatusResponse

router = APIRouter(prefix="/api/v1/orders", tags=["orders"])

_order_agent = OrderAgent()


def get_order_agent() -> OrderAgent:
    """Dependency boundary for the shared OrderAgent instance."""
    return _order_agent


def validate_key(value):
    try:
        return TypeAdapter(IdempotencyKey).validate_python(value)
    except ValidationError:
        raise HTTPException(422, detail={"status": "NOT_EXECUTED", "error_code": "IDEMPOTENCY_KEY_REQUIRED"}) from None


@router.post("", response_model=OrderResponse, responses={202: {"model": OrderStatusResponse}})
async def create_order(
    request: OrderRequest,
    principal: Authenticated,
    order_agent: Annotated[OrderAgent, Depends(get_order_agent)],
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key", description="Required for every order operation. Reuse the same key for retries; never change parameters.")] = None,
) -> OrderResponse:
    require_owner(principal, request.user_id)
    key = validate_key(idempotency_key)
    result = await order_agent.run(
        user_id=request.user_id,
        product_id=request.product_id,
        quantity=request.quantity,
        idempotency_key=key,
    )
    order = getattr(result, "order", None)
    if result.success and isinstance(order, dict):
        return OrderResponse.model_validate(order)
    code = getattr(result, "error_code", None)
    if code == "ORDER_OUTCOME_UNKNOWN" or isinstance(order, dict) and order.get("status") == "UNKNOWN":
        return JSONResponse(status_code=202, content={"status": "UNKNOWN", "error_code": "ORDER_OUTCOME_UNKNOWN"})
    if code == "IDEMPOTENCY_CONFLICT":
        raise HTTPException(409, detail={"status": "NOT_EXECUTED", "error_code": code})
    if code == "ORDER_INVALID_ARGUMENTS":
        raise HTTPException(422, detail={"status": "NOT_EXECUTED", "error_code": code})
    if isinstance(order, dict) and order.get("status") == "NOT_EXECUTED":
        raise HTTPException(503, detail={"status": "NOT_EXECUTED", "error_code": code or "ORDER_NOT_EXECUTED"})

    error = getattr(result, "error", None)
    if not error and isinstance(order, dict):
        error = order.get("error")
    error = error or "订单服务暂时不可用"

    if getattr(result, "error_code", None) in {"SCHEMA_ERROR", "MCP_BUSINESS_ERROR"}:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail="订单服务返回无效数据")

    if "库存不足" in error:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="库存不足")
    if "商品不存在" in error:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="商品不存在")
    if "quantity" in error or "不能为空" in error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="订单参数非法",
        )
    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="订单服务暂时不可用",
    )


@router.get("/status", response_model=OrderStatusResponse)
async def get_order_status(
    principal: Authenticated,
    order_agent: Annotated[OrderAgent, Depends(get_order_agent)],
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key", description="Required. NOT_FOUND means no committed receipt, not proof that an in-flight order did not execute.")] = None,
) -> OrderStatusResponse:
    # Identity comes exclusively from the verified principal; keys never authorize access.
    return await order_agent.get_status(principal.user_id, validate_key(idempotency_key))
