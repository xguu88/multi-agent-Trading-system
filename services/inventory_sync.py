"""Synchronize product stock data to Redis."""

from __future__ import annotations

import time
from typing import Any, Iterable

import redis.asyncio as redis
import structlog
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff

from models.schemas import Product
from services.database import DatabaseService

logger = structlog.get_logger()


class InventorySyncService:
    """Write product stock values to Redis without coupling writes to an Agent."""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6379,
        db: int = 0,
        redis_client: Any = None,
        database_service: DatabaseService | None = None,
    ) -> None:
        self._unavailable_until = 0.0
        self.database_service = database_service or DatabaseService()
        self.redis = redis_client or redis.Redis(
            host=host,
            port=port,
            db=db,
            socket_connect_timeout=2,
            socket_timeout=2,
            retry=Retry(NoBackoff(), 0),
        )

    async def sync_product_stock(self, product_id: str, stock: int) -> bool:
        """Write one stock value and report whether Redis accepted it."""
        if time.monotonic() < self._unavailable_until:
            return False

        try:
            await self.redis.set(f"inventory:{product_id}", int(stock))#把商品 product_id 的库存 stock 写入 Redis，key 格式inventory:{商品ID}，值为库存数字。
            return True
        except Exception as exc:
            self._unavailable_until = time.monotonic() + 1.0
            logger.warning(
                "inventory_sync.write_failed",
                product_id=product_id,
                error_type=type(exc).__name__,
            )
            return False

    async def sync_all_products(
        self, products: Iterable[Product] | None = None
    ) -> int:
        """Synchronize database inventory, or an explicitly supplied product list."""
        if products is None:
            try:
                inventory_rows = await self.database_service.get_all_inventory()
            except Exception as exc:
                logger.warning("inventory_sync.database_failed", error_type=type(exc).__name__)
                return 0
            stock_items = (
                (item.product_id, item.stock) for item in inventory_rows
            )
        else:
            stock_items = (
                (product.product_id, product.stock) for product in products
            )

        if time.monotonic() < self._unavailable_until:
            return 0

        items = list(stock_items)
        if not items:
            return 0

        try:
            pipe = self.redis.pipeline()
            for product_id, stock in items:
                pipe.set(f"inventory:{product_id}", int(stock))
            await pipe.execute()
            return len(items)
        except Exception as exc:
            self._unavailable_until = time.monotonic() + 1.0
            logger.warning(
                "inventory_sync.write_failed",
                product_count=len(items),
                error_type=type(exc).__name__,
            )
            return 0

    async def close(self) -> None:
        """Close the owned Redis client when supported."""
        close = getattr(self.redis, "aclose", None)
        if close is not None:
            await close()
        await self.database_service.close()
