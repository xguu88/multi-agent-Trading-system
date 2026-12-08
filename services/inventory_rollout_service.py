"""Local shadow controller, explicit injection only; never promotes shadow.

No config/DB/Redis lookup, API wiring, worker, or background scheduling. Controls
are per-instance on one asyncio loop, NOT cross-process production rollouts.
"""
from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Callable
import hashlib
from time import perf_counter
from typing import Annotated, Protocol

from pydantic import Field, TypeAdapter
import structlog
from models.schemas import InventoryResult, Product
from models.inventory_rollout_schemas import (
    InventoryRolloutConfig, InventoryRolloutObservation,
    InventoryRolloutResult, InventoryShadowComparison,
)

logger = structlog.get_logger()


class InventoryAgentRunner(Protocol):
    async def run(self, *, products: list[Product]) -> InventoryResult: ...


class InventoryRolloutService:
    def __init__(self, primary_agent: InventoryAgentRunner, shadow_agent: InventoryAgentRunner,
                 *, config: InventoryRolloutConfig | None = None,
                 bucket_provider: Callable[[str], int] | None = None,
                 shadow_start=None):
        self.primary_agent = primary_agent
        self.shadow_agent = shadow_agent
        self._config = config if config is not None else InventoryRolloutConfig()
        if not isinstance(self._config, InventoryRolloutConfig):
            raise TypeError('ROLLOUT_INVALID_CONFIG')
        self.bucket_provider = bucket_provider or self._bucket
        self._revision = 0
        self._change_reason = 'CONFIG_CHANGED'
        self._tasks: set[asyncio.Task] = set()
        self.shadow_start = shadow_start

    @staticmethod
    def _bucket(key: str) -> int:
        # Stable local sampling; not authentication, user assignment or reward.
        return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big') % 10_000

    @property
    def config(self) -> InventoryRolloutConfig:
        return self._config

    async def set_config(self, config: InventoryRolloutConfig) -> None:
        await self._replace_config(config, 'CONFIG_CHANGED')

    async def rollback(self) -> None:
        await self._replace_config(InventoryRolloutConfig(), 'ROLLED_BACK')

    async def _replace_config(self, config, reason):
        if not isinstance(config, InventoryRolloutConfig):
            raise TypeError('ROLLOUT_INVALID_CONFIG')
        self._config = config
        self._revision += 1
        self._change_reason = reason
        tasks = tuple(self._tasks)
        for task in tasks: task.cancel()
        # Drain cooperative read-only tasks; their errors are handled by run().
        if tasks: await asyncio.gather(*tasks, return_exceptions=True)
        logger.info('inventory_rollout.control', enabled=config.enabled,
                    percentage=config.percentage, action=reason, cancelled=len(tasks))

    @staticmethod
    def _observe(result: InventoryResult, product_id: str) -> InventoryRolloutObservation:
        state = result.stock_states.get(product_id)
        return InventoryRolloutObservation(
            present=state is not None, stock=state.stock if state else None,
            available=product_id in result.available_products,
            status=state.status if state else None, source=state.source if state else None)

    @staticmethod
    def _finish(report: InventoryRolloutResult) -> InventoryRolloutResult:
        counts = Counter(reason for item in report.comparisons for reason in item.mismatch_reason)
        # No sample key, product IDs, stocks, raw exceptions or Agent data logs.
        logger.info('inventory_rollout.observation', outcome=report.outcome,
                    compared=len(report.comparisons),
                    matches=sum(item.match for item in report.comparisons),
                    mismatch_reason=dict(counts), error_code=report.error_code,
                    error_type=report.error_type)
        return report

    async def run(self, products: list[Product], *, sample_key: str) -> InventoryRolloutResult:
        products = TypeAdapter(Annotated[list[Product], Field(max_length=100)]).validate_python(products, strict=True)
        sample_key = TypeAdapter(Annotated[str, Field(min_length=1, max_length=128)]).validate_python(sample_key, strict=True)
        config, revision = self._config, self._revision
        enabled = config.enabled and config.percentage > 0
        selected = False
        if enabled:
            bucket = self.bucket_provider(sample_key)
            if type(bucket) is not int or not 0 <= bucket < 10_000:
                raise ValueError('ROLLOUT_INVALID_SAMPLE_BUCKET')
            selected = bucket < config.percentage * 100
        # Shadow cannot mutate primary's product objects.
        shadow_products = [p.model_copy(deep=True) for p in products] if selected else []
        ids = list(dict.fromkeys(p.product_id for p in products))
        primary = await self.primary_agent.run(products=products)
        if not isinstance(primary, InventoryResult):
            raise TypeError('ROLLOUT_PRIMARY_RESULT_INVALID')

        timer_start = None
        elapsed = None

        def report(outcome, **kwargs):
            latency = elapsed if elapsed is not None else ((perf_counter() - timer_start) * 1000 if timer_start is not None else None)
            return self._finish(InventoryRolloutResult(primary=primary,
                selected=selected, control_revision=revision, outcome=outcome,
                shadow_latency_ms=latency, **kwargs))

        if not primary.success: return report('PRIMARY_FAILED')
        if not selected: return report('DISABLED' if not enabled else 'NOT_SAMPLED')
        if revision != self._revision: return report(self._change_reason)
        if self.shadow_start is not None:
            await self.shadow_start()
        if revision != self._revision: return report(self._change_reason)
        # Excludes primary and START persistence; includes task scheduling,
        # shadow execution and cooperative timeout/cancellation completion.
        timer_start = perf_counter()
        task = asyncio.create_task(self.shadow_agent.run(products=shadow_products))
        self._tasks.add(task)
        try:
            shadow = await asyncio.wait_for(task, config.shadow_timeout_ms / 1000)
            if not isinstance(shadow, InventoryResult):
                raise TypeError('ROLLOUT_SHADOW_RESULT_INVALID')
        except asyncio.CancelledError:
            # Caller cancellation propagates; only controller-driven cancellation
            # becomes a rollback observation, leaving the primary result intact.
            if asyncio.current_task().cancelling() or revision == self._revision:
                raise
            return report(self._change_reason, shadow_executed=True)
        except TimeoutError:
            return report('SHADOW_TIMEOUT', shadow_executed=True,
                          error_code='SHADOW_TIMEOUT', error_type='TimeoutError')
        except Exception as exc:
            # Deliberate observation fault-isolation boundary, NOT silent success.
            # Shadow program errors are recorded, but can never replace primary.
            return report('SHADOW_ERROR', shadow_executed=True,
                          error_code='SHADOW_ERROR', error_type=type(exc).__name__)
        finally:
            elapsed = (perf_counter() - timer_start) * 1000
            self._tasks.discard(task)
        if revision != self._revision: return report(self._change_reason, shadow_executed=True)
        if not shadow.success:
            return report('SHADOW_FAILED', shadow=shadow, shadow_executed=True,
                          error_code='SHADOW_AGENT_FAILED')
        comparisons = []
        for product_id in ids:
            old, new = self._observe(primary, product_id), self._observe(shadow, product_id)
            reasons = InventoryShadowComparison.reasons(old, new)
            comparisons.append(InventoryShadowComparison(product_id=product_id,
                primary=old, shadow=new, match=not reasons, mismatch_reason=reasons))
        return report('COMPLETED', shadow=shadow, shadow_executed=True,
                      comparisons=tuple(comparisons))
