"""Explicit isolated gray-read policy. No Agent wiring or cache-ready authority.

Caller supplies readiness per read; default SQL_ONLY. A rebuild result alone
does not establish readiness. Every read obtains a SQLite authority baseline.
"""
from __future__ import annotations

import asyncio
import structlog
from pydantic import TypeAdapter
from redis.exceptions import RedisError

from models.inventory_cache_schemas import InventoryCacheRecord, InventoryUpdateStatus
from models.inventory_read_schemas import (
    InventoryAuthoritySnapshot, InventoryProductId, InventoryReadResult, InventoryReadStatus,
)
from services.database import DatabaseService
from services.redis_inventory_v2 import RedisInventoryV2Service

logger = structlog.get_logger()
product_id_adapter = TypeAdapter(InventoryProductId)


class InventoryReadPolicyService:
    def __init__(self, database: DatabaseService, redis_v2: RedisInventoryV2Service,
                 *, cache_timeout_ms: int = 2_000):
        if database.engine.dialect.name != 'sqlite':
            raise ValueError('READ_POLICY_SQLITE_REQUIRED')
        if type(cache_timeout_ms) is not int or not 1 <= cache_timeout_ms <= 300_000:
            raise ValueError('READ_POLICY_INVALID_TIMEOUT')
        self.database = database
        self.redis_v2 = redis_v2
        self.cache_timeout_ms = cache_timeout_ms

    @staticmethod
    def _finish(result: InventoryReadResult) -> InventoryReadResult:
        logger.info('inventory_read_policy.result', status=result.status.value,
                    source=result.source, degraded=result.degraded,
                    error_code=result.error_code)
        return result

    async def get_stock(self, product_id: str, *, cache_ready: bool = False,
                        rebuilding: bool = False) -> InventoryReadResult:
        if type(cache_ready) is not bool or type(rebuilding) is not bool:
            raise ValueError('READ_POLICY_INVALID_FLAGS')
        product_id = product_id_adapter.validate_python(product_id, strict=True)
        # DB errors propagate. Never trust a positive cache without DB evidence.
        row = await self.database.get_inventory(product_id)
        if row is None:
            return self._finish(InventoryReadResult(
                product_id=product_id, stock=None, status=InventoryReadStatus.SQL_ONLY,
                source='SQLITE', sqlite_version=None, authoritative_confirmed=False,
                degraded=True, error_code='INVENTORY_AUTHORITY_NOT_FOUND'))
        authority = InventoryAuthoritySnapshot(
            product_id=row.product_id, stock=row.stock, version=row.version)
        if authority.product_id != product_id:
            raise ValueError('INVENTORY_AUTHORITY_PRODUCT_MISMATCH')

        def sql(status, code=None, cache_version=None):
            return self._finish(InventoryReadResult(
                product_id=product_id, stock=authority.stock, status=status,
                source='SQLITE', sqlite_version=authority.version,
                cache_version=cache_version, authoritative_confirmed=True,
                degraded=code is not None, error_code=code))

        if rebuilding:
            return sql(InventoryReadStatus.REBUILDING, 'CACHE_REBUILDING')
        if not cache_ready:
            return sql(InventoryReadStatus.SQL_ONLY)
        try:
            cached = await asyncio.wait_for(self.redis_v2.get_inventory_v2(product_id),
                                            timeout=self.cache_timeout_ms / 1000)
        except (RedisError, ConnectionError, TimeoutError):
            cached = InventoryUpdateStatus.CACHE_UNAVAILABLE
        if cached == InventoryUpdateStatus.CACHE_UNAVAILABLE:
            return sql(InventoryReadStatus.CACHE_UNAVAILABLE, 'CACHE_UNAVAILABLE')
        if cached is None:
            return sql(InventoryReadStatus.SQL_ONLY, 'CACHE_MISSING')
        if not isinstance(cached, InventoryCacheRecord):
            raise TypeError('READ_POLICY_INVALID_SERVICE_RESULT')
        if cached.product_id != product_id:
            return sql(InventoryReadStatus.CACHE_UNAVAILABLE, 'CACHE_PRODUCT_MISMATCH')
        if cached.version < authority.version:
            return sql(InventoryReadStatus.STALE, 'CACHE_STALE', cached.version)
        if cached.version == authority.version and cached.stock != authority.stock:
            return sql(InventoryReadStatus.CACHE_UNAVAILABLE,
                       'CACHE_VERSION_CONFLICT', cached.version)
        return self._finish(InventoryReadResult(
            product_id=product_id, stock=cached.stock, status=InventoryReadStatus.READY,
            source='REDIS_V2', sqlite_version=authority.version,
            cache_version=cached.version, authoritative_confirmed=False))
