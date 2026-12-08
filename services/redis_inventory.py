"""Redis-backed real-time inventory lookup service."""

from __future__ import annotations

import time
from typing import Any

import redis.asyncio as redis
import structlog
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff

logger = structlog.get_logger()


class RedisInventoryService:
    """Read product stock values from Redis without owning fallback policy."""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6379,
        db: int = 0,
        redis_client: Any = None,
    ) -> None:
        self._unavailable_until = 0.0
        self.redis = redis_client or redis.Redis(
            host=host,
            port=port,
            db=db,
            socket_connect_timeout=0.5,
            socket_timeout=0.5,
            retry=Retry(NoBackoff(), 0),
        )

    async def get_stock(self, product_id: str) -> int | None:
        """Return Redis stock for a product, or None when absent/unavailable."""
        if time.monotonic() < self._unavailable_until:
            return None

        key = f"inventory:{product_id}"
        try:
            value = await self.redis.get(key)
            if value is None:
                return None
            return int(value)
        except Exception as exc:
            self._unavailable_until = time.monotonic() + 1.0
            logger.warning(
                "redis_inventory.lookup_failed",
                product_id=product_id,
                error_type=type(exc).__name__,
            )
            return None

    async def get_batch_stock(
        self, product_ids: list[str]
    ) -> dict[str, int | None] | None:
        """Read multiple inventory keys in one Redis pipeline round trip."""
        unique_ids = list(dict.fromkeys(product_ids))
        if not unique_ids:
            return {}
        if time.monotonic() < self._unavailable_until:
            return None

        try:
            pipeline = self.redis.pipeline(transaction=False)
            for product_id in unique_ids:
                pipeline.get(f"inventory:{product_id}")#不要来返一直查询，直接多次取出id
            values = await pipeline.execute()#统一执行查询操作
            return {
                product_id: int(value) if value is not None else None
                for product_id, value in zip(unique_ids, values)
            }
        except Exception as exc:
            self._unavailable_until = time.monotonic() + 1.0
            logger.warning(
                "redis_inventory.batch_lookup_failed",
                product_count=len(unique_ids),
                error_type=type(exc).__name__,
            )
            return None
