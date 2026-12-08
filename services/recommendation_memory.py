"""Shared request preparation/completion for both orchestration paths."""
import asyncio

import redis.asyncio as redis
from sqlalchemy.exc import SQLAlchemyError
import structlog

from config import get_settings
from models.memory_schemas import MemoryStatus, StrategyStatus
from services.feature_store import FeatureStore
from services.memory_store import MemoryStore, AttributionError
from services.memory_validation import MemoryPayloadError, validate_feature_snapshot
from services.session_prompt import build_session_prompt

logger = structlog.get_logger()
STORAGE_ERRORS = (SQLAlchemyError, OSError, TimeoutError)


class PersistentFeatureStore(FeatureStore):
    """SQLite-authoritative features; Redis is only for legacy snapshot deletion.

    The write-only features:v1 snapshot has no runtime consumers. Do not publish
    it: an in-flight read could otherwise resurrect cleared history after DEL.
    Reads always rebuild and validate durable rows, including after Redis failure.
    """
    def __init__(self, store, redis_client=None):
        super().__init__(redis_client, ttl=max(8 * 86400, store.settings.feature_ttl_seconds))
        self.store = store

    async def get_user_features(self, user_id):
        return validate_feature_snapshot(await self.store.features(user_id), user_id)

    async def clear_cache(self, user_id):
        """Delete only this user's legacy snapshot; False means erasure unconfirmed.

        Keep this cleanup for deployments with keys from the previous version.
        All workers must run the no-publication version before relying on DEL;
        this cannot fence an older worker that still executes the retired SET.
        """
        if self.redis is not None:
            try:
                await asyncio.wait_for(self.redis.delete("features:v1:" + user_id), 0.2)
            except (redis.RedisError, TimeoutError, OSError) as exc:
                logger.warning("memory.cache_clear_failed", error_type=type(exc).__name__)
                return False
        return True


class RecommendationMemory:
    def __init__(self, store=None, feature_store=None):
        self.store = store or MemoryStore()
        self.features = feature_store or PersistentFeatureStore(self.store)

    async def prepare(self, user_id, session_id, scene, context, request_id):
        prepared_at = self.store.clock()
        memory = MemoryStatus(session_id=session_id)
        restored = []
        if self.store.settings.memory_enabled:
            try:
                restored = await self.store.restore_session(user_id, session_id)
            except MemoryPayloadError as exc:
                memory.degraded = True
                memory.error_codes.extend(["SESSION_READ_FAILED", exc.code])
                logger.warning("memory.payload_rejected", domain=exc.domain, error_code=exc.code)
            except STORAGE_ERRORS as exc:
                memory.degraded = True
                memory.error_codes.append("SESSION_READ_FAILED")
                logger.warning("memory.restore_failed", error_type=type(exc).__name__)
        # Only an empty/default scene inherits a previous requirement. Explicit
        # current constraints are NEVER concatenated with old constraints.
        query = scene
        if restored and scene in {"", "homepage"}:
            query = restored[-1]["need"]
        merged = dict(context)
        # HTTP already bounds scene to 2000 characters. Preserve its exact content,
        # including constraints at the end; historical budget is independent.
        merged["current_request"] = query
        history, budget_code, retained_turns = build_session_prompt(
            restored, self.store.settings.session_prompt_chars)
        merged["session_memory"] = history
        if budget_code:
            memory.degraded = True
            memory.error_codes.append(budget_code)
            logger.info("memory.prompt_budget", error_code=budget_code,
                        source_turns=len(restored), retained_turns=retained_turns,
                        history_chars=len(history), limit=self.store.settings.session_prompt_chars)
        merged["memory_enabled"] = self.store.settings.memory_enabled
        memory.restored_turns = len(restored)
        try:
            await self.store.settle()
            strategy, assignment_id = await self.store.assign(user_id, session_id, request_id)
        except STORAGE_ERRORS as exc:
            strategy, assignment_id = StrategyStatus(degraded=True, error_code="EXPERIMENT_UNAVAILABLE"), None
            logger.warning("experiment.fallback", error_type=type(exc).__name__)
        return {"query": query, "context": merged, "memory": memory,
                "strategy": strategy, "assignment_id": assignment_id,
                "prepared_at": prepared_at}

    async def complete(self, prepared, user_id, session_id, products, rec_result, profile_result):
        memory, strategy = prepared["memory"], prepared["strategy"]
        if profile_result.data.get("memory_degraded"):
            memory.degraded = True
            memory.error_codes.append("HISTORY_READ_FAILED")
            code = profile_result.data.get("memory_error_code")
            if code and code not in memory.error_codes:
                memory.error_codes.append(code)
        if self.store.settings.memory_enabled:
            try:
                await self.store.save_session(user_id, session_id, prepared["query"], products,
                                              preferences=profile_result.data.get("explicit_preferences", {}).get("categories", []),
                                              prepared_at=prepared["prepared_at"])
            except STORAGE_ERRORS as exc:
                memory.degraded = True
                memory.error_codes.append("SESSION_WRITE_FAILED")
                logger.warning("memory.save_failed", error_type=type(exc).__name__)
        actual = rec_result.data.get("executed_strategy")
        # Failed/foreign/fallback ranking cannot be attributed to the assigned arm.
        if not rec_result.success or rec_result.degraded or actual != strategy.strategy:
            strategy.degraded = True
            strategy.error_code = "STRATEGY_NOT_EXECUTED"
        elif products and prepared["assignment_id"]:
            try:
                strategy.exposure_id = await self.store.expose(user_id, prepared["assignment_id"], actual, products)
            except AttributionError as exc:
                # Session clear/assignment expiry may race an in-flight request.
                strategy.degraded = True
                strategy.error_code = exc.code
                logger.warning("experiment.exposure_rejected", error_code=exc.code)
            except STORAGE_ERRORS as exc:
                strategy.degraded = True
                strategy.error_code = "EXPOSURE_WRITE_FAILED"
                logger.warning("experiment.exposure_failed", error_type=type(exc).__name__)
        logger.info("experiment.executed", mode=strategy.mode, selected=strategy.strategy,
                    actual=actual, exposure_id=strategy.exposure_id, degraded=strategy.degraded)
        return memory, strategy


_shared_runtime = None


def get_recommendation_memory():
    global _shared_runtime
    if _shared_runtime is None:
        settings = get_settings()
        store = MemoryStore(settings=settings)
        cache = redis.Redis(host=settings.redis_host, port=settings.redis_port, db=settings.redis_db,
                            decode_responses=True, socket_connect_timeout=0.15, socket_timeout=0.15)
        _shared_runtime = RecommendationMemory(store, PersistentFeatureStore(store, cache))
    return _shared_runtime


async def close_recommendation_memory():
    if _shared_runtime is not None:
        await _shared_runtime.store.close()
        if _shared_runtime.features.redis is not None:
            await _shared_runtime.features.redis.aclose()
