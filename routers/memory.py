"""Authenticated user-owned memory and feedback endpoints."""
from fastapi import APIRouter, HTTPException, Path
from sqlalchemy.exc import SQLAlchemyError
import structlog

from models.memory_schemas import BehaviorEvent, FeedbackEvent, WriteStatus
from services.memory_store import AttributionError
from services.recommendation_memory import get_recommendation_memory
from services.authentication import Authenticated, require_owner

router = APIRouter(prefix="/api/v1", tags=["memory"])
logger = structlog.get_logger()


async def storage_call(operation):
    try:
        return await operation
    except AttributionError as exc:
        raise HTTPException(status_code=409, detail={"error_code": exc.code}) from exc
    except (SQLAlchemyError, OSError, TimeoutError) as exc:
        logger.warning("memory.write_failed", error_type=type(exc).__name__)
        raise HTTPException(status_code=503, detail={"error_code": "PERSISTENCE_UNAVAILABLE"}) from exc


@router.post("/behavior-events", response_model=WriteStatus)
async def behavior_event(event: BehaviorEvent, principal: Authenticated):
    require_owner(principal, event.user_id)
    return WriteStatus(status=await storage_call(get_recommendation_memory().store.record_event(event)))


@router.post("/feedback", response_model=WriteStatus)
async def feedback(event: FeedbackEvent, principal: Authenticated):
    require_owner(principal, event.user_id)
    return WriteStatus(status=await storage_call(get_recommendation_memory().store.feedback(event)))


@router.delete("/users/{user_id}/sessions/{session_id}", response_model=WriteStatus)
async def clear_session(principal: Authenticated, user_id: str = Path(min_length=1, max_length=64),
                        session_id: str = Path(min_length=1, max_length=64)):
    require_owner(principal, user_id)
    await storage_call(get_recommendation_memory().store.clear_session(user_id, session_id))
    return WriteStatus(status="cleared")


@router.delete("/users/{user_id}/memory", response_model=WriteStatus)
async def clear_user(principal: Authenticated, user_id: str = Path(min_length=1, max_length=64)):
    require_owner(principal, user_id)
    runtime = get_recommendation_memory()
    await storage_call(runtime.store.clear_user(user_id))
    cache_cleared = await runtime.features.clear_cache(user_id)
    return WriteStatus(status="cleared", degraded=not cache_cleared,
                       error_code=None if cache_cleared else "CACHE_CLEAR_FAILED")
