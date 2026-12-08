"""Agent-facing inventory query adapter with MCP and Redis fallback."""
# MCP first, then local Redis; callers own the product snapshot fallback.
from __future__ import annotations

from typing import Any
import asyncio
from collections.abc import Callable
from typing import Annotated

import structlog
from pydantic import Field, TypeAdapter, ValidationError
from redis.exceptions import RedisError
from models.tool_schemas import BatchStockResponse, StockResponse

from config import get_settings
from services.mcp_client import MCPClient, get_shared_mcp_client
from services.redis_inventory import RedisInventoryService
from models.inventory_read_schemas import InventoryProductId
from models.inventory_batch_read_schemas import (
    BatchInventoryReadItem, BatchInventoryReadResult, InventoryCacheReadiness,
)
from services.inventory_read_policy import InventoryReadPolicyService

logger = structlog.get_logger()


class InventoryPolicyQueryService:
    """Explicit isolated adapter; never selected by config or production API.

    Readiness is sampled once per batch, not inferred from cache contents or a
    successful rebuild. No MCP, v1 Redis, orders or new cache writes.
    """
    def __init__(self, policy: InventoryReadPolicyService, *,
                 readiness_provider: Callable[[], InventoryCacheReadiness] | None = None,
                 max_concurrent: int = 8):
        if type(max_concurrent) is not int or not 1 <= max_concurrent <= 32:
            raise ValueError('INVENTORY_ADAPTER_INVALID_CONCURRENCY')
        self.policy = policy
        self.readiness_provider = readiness_provider or InventoryCacheReadiness
        self.max_concurrent = max_concurrent

    async def get_batch_read(self, product_ids: list[str]) -> BatchInventoryReadResult:
        ids = TypeAdapter(Annotated[list[InventoryProductId], Field(max_length=100)]).validate_python(
            product_ids, strict=True)
        ids = list(dict.fromkeys(ids))
        if not ids:
            return BatchInventoryReadResult(items=())
        readiness = self.readiness_provider()
        if not isinstance(readiness, InventoryCacheReadiness):
            raise TypeError('INVENTORY_ADAPTER_INVALID_READINESS')
        limiter = asyncio.Semaphore(self.max_concurrent)

        async def read(product_id):
            async with limiter:
                result = await self.policy.get_stock(product_id,
                    cache_ready=readiness.cache_ready, rebuilding=readiness.rebuilding)
                if result.product_id != product_id:
                    raise ValueError('INVENTORY_ADAPTER_PRODUCT_MISMATCH')
                return BatchInventoryReadItem(**result.model_dump(),
                    available=result.stock is not None and result.stock > 0)

        # TaskGroup cancels sibling work if a program/authority error propagates;
        # no partial batch masquerades as success or legacy snapshot fallback.
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(read(pid)) for pid in ids]
        return BatchInventoryReadResult(items=tuple(task.result() for task in tasks))

    async def get_batch_stock_details(self, product_ids: list[str]) -> BatchInventoryReadResult:
        return await self.get_batch_read(product_ids)

    async def get_batch_stock(self, product_ids: list[str]) -> dict[str, int | None]:
        return (await self.get_batch_read(product_ids)).stocks

    async def get_stock(self, product_id: str) -> int | None:
        return (await self.get_batch_read([product_id])).items[0].stock


class InventoryQueryService:
    def __init__(
        self,
        mcp_client: MCPClient | None = None,
        redis_service: RedisInventoryService | None = None,
        mcp_enabled: bool | None = None,
    ) -> None:
        settings = get_settings()
        self.mcp_enabled = settings.mcp_enabled if mcp_enabled is None else mcp_enabled
        self.mcp_client = mcp_client or get_shared_mcp_client()
        self.redis_service = redis_service or RedisInventoryService(
            host=settings.redis_host,
            port=settings.redis_port,
            db=settings.redis_db,
        )

    async def get_stock(self, product_id: str) -> int | None:
        if self.mcp_enabled:
            response = await self.mcp_client.call_tool(
                "get_inventory_stock",
                {"product_id": product_id},
            )
            stock = self._extract_stock(response, product_id)
            if stock is not None:
                return stock

        try:
            value = await self.redis_service.get_stock(product_id)
            return StockResponse(product_id=product_id, stock=value, source="redis").stock
        except (RedisError, ConnectionError, TimeoutError, ValidationError) as exc:
            logger.warning(
                "inventory_query.redis_failed",
                product_id=product_id,
                error_type=type(exc).__name__,
            )
            return None

    async def get_batch_stock(
        self, product_ids: list[str]
    ) -> dict[str, int | None] | None:
        details = await self.get_batch_stock_details(product_ids)
        return details.stocks if details is not None else None

    async def get_batch_stock_details(self, product_ids: list[str]) -> BatchStockResponse | None:
        """Preserve source metadata per call, without mutable shared request state."""
        if self.mcp_enabled:
            response = await self.mcp_client.call_tool(
                "get_inventory_batch_stock",
                {"product_ids": product_ids},
            )
            payload = response.get("result", response) if isinstance(response, dict) else response
            if payload is not None:
                try:
                    details = BatchStockResponse.model_validate(payload)
                    if set(details.stocks) != set(product_ids):
                        logger.warning("inventory_query.incomplete_batch", error_code="MCP_BUSINESS_ERROR")
                    else:
                        return details
                except ValidationError as exc:
                    logger.warning("inventory_query.invalid_batch", error_code="MCP_SCHEMA_ERROR",
                                   fields=[str(e["loc"]) for e in exc.errors(include_input=False)])

        try:
            stocks = await self.redis_service.get_batch_stock(product_ids)
            if stocks is None:
                return None
            return BatchStockResponse(stocks={pid: stocks.get(pid) for pid in product_ids},
                                      sources={pid: "redis" for pid in product_ids})
        except (RedisError, ConnectionError, TimeoutError, ValidationError) as exc:
            logger.warning(
                "inventory_query.batch_redis_failed",
                product_count=len(product_ids),
                error_type=type(exc).__name__,
            )
            return None

    @staticmethod
    def _extract_stock(response: Any, expected_id: str | None = None) -> int | None:
        if not isinstance(response, dict):
            return None
        try:
            details = StockResponse.model_validate(response.get("result", response))
            if expected_id is not None and details.product_id != expected_id:
                logger.warning("inventory_query.wrong_product", error_code="MCP_BUSINESS_ERROR")
                return None
            return details.stock
        except ValidationError:
            logger.warning("inventory_query.invalid_stock", error_code="MCP_SCHEMA_ERROR")
            return None

    @staticmethod
    def _extract_batch_stock(response: Any) -> dict[str, int | None] | None:
        if not isinstance(response, dict):
            return None
        payload = response.get("stocks")
        if payload is None and isinstance(response.get("result"), dict):
            payload = response["result"].get("stocks")
        if not isinstance(payload, dict):
            return None

        try:
            return BatchStockResponse.model_validate({"stocks": payload}).stocks
        except ValidationError:
            logger.warning("inventory_query.invalid_batch", error_code="MCP_SCHEMA_ERROR")
            return None
