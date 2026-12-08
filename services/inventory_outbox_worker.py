"""Explicit isolated Outbox delivery passes; no auto-start, DDL or DB facts writes.

Caller owns Repository and Redis v2 client lifecycle. A cancelled/crashed pass
leaves PROCESSING leases for expiry recovery; delivery is at least once.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import structlog
from redis.exceptions import RedisError

from models.inventory_cache_schemas import InventoryUpdateStatus
from services.inventory_outbox_repository import InventoryOutboxRepository
from services.redis_inventory_v2 import RedisInventoryV2Service

logger = structlog.get_logger()


@dataclass(frozen=True)
class OutboxPassResult:
    recovered: int = 0
    claimed: int = 0
    delivered: int = 0
    failed: int = 0  # Accepted failure transitions, including exhausted DEAD.
    lease_lost: int = 0


class InventoryOutboxWorker:
    """One bounded pass at a time; scheduling/deployment remains caller-owned.

    No lease renewal: an expired owner cannot finalize even if Redis applied its
    write. Version fencing makes subsequent duplicate/stale delivery safe.
    VERSION_CONFLICT is retried unchanged, never 'repaired' by inventing a version.
    """

    def __init__(self, repository: InventoryOutboxRepository,
                 redis_v2: RedisInventoryV2Service, *, batch_size: int = 1,
                 processing_timeout_ms: int = 30_000,
                 delivery_timeout_ms: int = 5_000,
                 retry_delay_ms: int = 1_000):
        for value, minimum, maximum in (
            (batch_size, 1, 100), (processing_timeout_ms, 1, 300_000),
            (delivery_timeout_ms, 1, 300_000), (retry_delay_ms, 0, 86_400_000),
        ):
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError('OUTBOX_INVALID_WORKER_CONFIG')
        self.repository = repository
        self.redis_v2 = redis_v2
        self.batch_size = batch_size
        self.processing_timeout_ms = processing_timeout_ms
        self.delivery_timeout_ms = delivery_timeout_ms
        self.retry_delay_ms = retry_delay_ms

    async def run_once(self) -> OutboxPassResult:
        """Recover expired leases, then deliver one batch; never sleep/retry inline."""
        recovered = await self.repository.recover_stuck_processing(self.batch_size)
        events = await self.repository.claim_batch(
            self.batch_size, processing_timeout_ms=self.processing_timeout_ms)
        delivered = failed = lease_lost = 0
        for event in events:
            try:
                status = await asyncio.wait_for(
                    self.redis_v2.update_inventory_v2(
                        event.product_id, event.stock, event.stock_version),
                    timeout=self.delivery_timeout_ms / 1000)
            except (RedisError, ConnectionError, TimeoutError):
                # Known transport failures only. Cancellation and program bugs
                # propagate, preserving the PROCESSING lease for recovery.
                status = InventoryUpdateStatus.CACHE_UNAVAILABLE
            status = InventoryUpdateStatus(status)  # Unknown protocol = error.
            if status in (InventoryUpdateStatus.APPLIED,
                          InventoryUpdateStatus.DUPLICATE,
                          InventoryUpdateStatus.STALE_REJECTED):
                accepted = await self.repository.mark_delivered(
                    event.event_id, event.lease_token)
                delivered += int(accepted)
            else:
                accepted = await self.repository.mark_failed(
                    event.event_id, event.lease_token, status.value,
                    retry_delay_ms=self.retry_delay_ms)
                failed += int(accepted)
            lease_lost += int(not accepted)
            # No raw exception, payload, identifiers or connection configuration.
            logger.info('inventory_outbox.delivery', outcome=status.value,
                        transition_accepted=accepted)
        return OutboxPassResult(recovered, len(events), delivered, failed, lease_lost)
