"""Isolated explicit SQLite -> Redis v2 snapshot pass. Never auto-started.

No migration, inventory/version writes, Outbox events or cache deletion. This
is a replayable cache population primitive, NOT a global cache readiness fence.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
import structlog

from models.database_models import InventoryModel
from models.inventory_cache_schemas import (
    InventoryUpdateStatus, MAX_CACHE_INTEGER,
)
from services.database import DatabaseService
from services.redis_inventory_v2 import RedisInventoryV2Service

logger = structlog.get_logger()


class AuthoritativeInventorySnapshot(BaseModel):
    """Exact SQLite facts; no normalization or fallback stock/version."""
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    product_id: str = Field(min_length=1, max_length=64,
                            pattern=r'^[A-Za-z0-9][A-Za-z0-9._-]*$')
    stock: int = Field(ge=0, le=MAX_CACHE_INTEGER)
    inventory_version: int = Field(ge=0, le=MAX_CACHE_INTEGER)


@dataclass(frozen=True)
class InventoryRebuildResult:
    scanned: int
    applied: int
    duplicate: int
    stale_rejected: int
    version_conflict: int
    cache_unavailable: int

    @property
    def fully_applied(self) -> bool:
        # Only this snapshot pass; NOT evidence of current/global DB alignment.
        return self.applied + self.duplicate == self.scanned


class InventorySnapshotRebuildService:
    def __init__(self, database: DatabaseService, redis_v2: RedisInventoryV2Service,
                 *, max_snapshot_items: int = 10_000,
                 delivery_timeout_ms: int = 5_000):
        if database.engine.dialect.name != 'sqlite':
            raise ValueError('REBUILD_SQLITE_REQUIRED')
        if (type(max_snapshot_items) is not int or not 1 <= max_snapshot_items <= 100_000
                or type(delivery_timeout_ms) is not int or not 1 <= delivery_timeout_ms <= 300_000):
            raise ValueError('REBUILD_INVALID_CONFIG')
        self.database = database
        self.redis_v2 = redis_v2
        self.max_snapshot_items = max_snapshot_items
        self.delivery_timeout_ms = delivery_timeout_ms

    async def _read_snapshot(self) -> list[AuthoritativeInventorySnapshot]:
        # One SELECT provides a SQLite statement snapshot. Read no relationships,
        # bound memory, and release DB read locks BEFORE any Redis I/O.
        async with self.database.session_factory() as session:
            rows = (await session.execute(select(
                InventoryModel.product_id, InventoryModel.stock, InventoryModel.version
            ).order_by(InventoryModel.product_id).limit(self.max_snapshot_items + 1))).all()
        if len(rows) > self.max_snapshot_items:
            raise ValueError('REBUILD_SNAPSHOT_LIMIT_EXCEEDED')
        # Validate the entire bounded snapshot before publishing its first row.
        return [AuthoritativeInventorySnapshot(
            product_id=r.product_id, stock=r.stock, inventory_version=r.version
        ) for r in rows]

    async def rebuild(self) -> InventoryRebuildResult:
        snapshot = await self._read_snapshot()
        counts = {status: 0 for status in InventoryUpdateStatus}
        for item in snapshot:
            try:
                status = await asyncio.wait_for(
                    self.redis_v2.update_inventory_v2(
                        item.product_id, item.stock, item.inventory_version),
                    timeout=self.delivery_timeout_ms / 1000)
            except TimeoutError:
                status = InventoryUpdateStatus.CACHE_UNAVAILABLE
            # Unknown protocol/program errors propagate; cancellation is not
            # converted into success. No Redis GET/version check outside Lua.
            counts[InventoryUpdateStatus(status)] += 1
        result = InventoryRebuildResult(
            len(snapshot), counts[InventoryUpdateStatus.APPLIED],
            counts[InventoryUpdateStatus.DUPLICATE],
            counts[InventoryUpdateStatus.STALE_REJECTED],
            counts[InventoryUpdateStatus.VERSION_CONFLICT],
            counts[InventoryUpdateStatus.CACHE_UNAVAILABLE])
        logger.info('inventory_snapshot.rebuild', scanned=result.scanned,
                    applied=result.applied, duplicate=result.duplicate,
                    stale_rejected=result.stale_rejected,
                    version_conflict=result.version_conflict,
                    cache_unavailable=result.cache_unavailable)
        return result
