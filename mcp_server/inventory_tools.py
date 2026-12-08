"""Inventory MCP tool implementations backed by existing services."""

from __future__ import annotations

from typing import Any

from services.database import DatabaseService
from services.redis_inventory import RedisInventoryService
from config import get_settings


def _redis_service():
    settings = get_settings()
    return RedisInventoryService(host=settings.redis_host, port=settings.redis_port, db=settings.redis_db)


async def get_inventory_stock(
    product_id: str,
    redis_service: RedisInventoryService | None = None,
    database_service: DatabaseService | None = None,
) -> dict[str, Any]:
    """Return Redis stock first, then fall back to database inventory."""
    owns_redis_service = redis_service is None
    redis_service = redis_service or _redis_service()

    try:
        stock = await redis_service.get_stock(product_id)
    finally:
        if owns_redis_service:
            close = getattr(redis_service.redis, "aclose", None)
            if close is not None:
                await close()

    if stock is not None:
        return {"product_id": product_id, "stock": stock, "source": "redis"}

    owns_database_service = database_service is None
    database_service = database_service or DatabaseService()
    try:
        inventory = await database_service.get_inventory(product_id)
        database_stock = inventory.stock if inventory is not None else None
        return {"product_id": product_id, "stock": database_stock,
                "source": "database" if database_stock is not None else "unknown"}
    finally:
        if owns_database_service:
            await database_service.close()


async def get_inventory_batch_stock(
    product_ids: list[str],
    redis_service: RedisInventoryService | None = None,
    database_service: DatabaseService | None = None,
) -> dict[str, dict[str, int | None]]:
    """Return batch Redis stock, preserving the existing database fallback."""
    unique_ids = list(dict.fromkeys(product_ids))
    owns_redis_service = redis_service is None
    redis_service = redis_service or _redis_service()

    try:
        stocks = await redis_service.get_batch_stock(unique_ids)
    finally:
        if owns_redis_service:
            close = getattr(redis_service.redis, "aclose", None)
            if close is not None:
                await close()

    if stocks is None:
        stocks = {product_id: None for product_id in unique_ids}
    sources = {pid: "redis" if stocks.get(pid) is not None else "unknown" for pid in unique_ids}

    missing_ids = [
        product_id for product_id in unique_ids if stocks.get(product_id) is None
    ]
    if not missing_ids:
        return {"stocks": stocks, "sources": sources}

    owns_database_service = database_service is None
    database_service = database_service or DatabaseService()
    try:
        for product_id in missing_ids:
            inventory = await database_service.get_inventory(product_id)
            if inventory is not None:
                stocks[product_id] = inventory.stock
                sources[product_id] = "database"
        return {"stocks": stocks, "sources": sources}
    finally:
        if owns_database_service:
            await database_service.close()
