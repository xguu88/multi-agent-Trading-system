"""Order MCP tool implementation backed exclusively by OrderService."""

from __future__ import annotations

from typing import Any

from services.order_service import OrderService


async def place_order(
    user_id: str,
    product_id: str,
    quantity: int,
    idempotency_key: str,
    order_service: OrderService | None = None,
) -> dict[str, Any]:
    """Place an order through the transactional business service."""
    owns_service = order_service is None
    service = order_service or OrderService()
    try:
        return await service.create_order(
            user_id=user_id,
            product_id=product_id,
            quantity=quantity,
            idempotency_key=idempotency_key,
        )
    finally:
        if owns_service:
            await service.close()


async def get_order_status(user_id: str, idempotency_key: str, order_service=None):
    service = order_service or OrderService()
    try:
        return await service.get_order_status(user_id, idempotency_key)
    finally:
        if order_service is None:
            await service.close()
