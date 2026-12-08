"""Human decisions only: explicit SQLite/Guard injection, no rollout execution."""
from datetime import datetime, timedelta, timezone
from typing import Annotated, Callable
from uuid import uuid4

from pydantic import Field, TypeAdapter
from sqlalchemy import select, text

from models.inventory_rollout_approval_schema import InventoryRolloutApproval, InventoryRolloutApprovalModel
from models.inventory_rollout_config import InventoryRolloutConfigModel
from models.inventory_rollout_guard_schema import InventoryRolloutGuardResult
from services.inventory_rollout_repository import validate_version


class RolloutApprovalError(ValueError):
    """Stable codes only, never user/history/SQL payloads."""


Label = Annotated[str, Field(min_length=1, max_length=64, pattern=r'^[A-Za-z0-9_.-]+$')]


def label(value):
    return TypeAdapter(Label).validate_python(value, strict=True)


def record(row):
    return InventoryRolloutApproval(approval_id=row.approval_id, rollout_version=row.rollout_version,
        guard_decision=row.guard_decision, approval_status=row.approval_status,
        requested_by=row.requested_by, reviewer=row.reviewer,
        created_at=datetime.fromisoformat(row.created_at), expires_at=datetime.fromisoformat(row.expires_at),
        reviewed_at=datetime.fromisoformat(row.reviewed_at) if row.reviewed_at else None,
        expired_reason=row.expired_reason,
        guard_snapshot=InventoryRolloutGuardResult.model_validate_json(row.guard_snapshot))


class InventoryRolloutApprovalService:
    def __init__(self, repository, guard, *, ttl_seconds: int = 1800,
                 clock: Callable[[], datetime] | None = None):
        if type(ttl_seconds) is not int or not 60 <= ttl_seconds <= 86400:
            raise ValueError('APPROVAL_TTL_INVALID')
        if guard.metrics.repository.database.engine.url != repository.database.engine.url:
            raise ValueError('APPROVAL_DATABASE_MISMATCH')
        self.repository, self.guard = repository, guard
        self.ttl_seconds = ttl_seconds
        self.clock = clock if clock is not None else lambda: datetime.now(timezone.utc)

    def _now(self):
        value = self.clock()
        if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
            raise ValueError('APPROVAL_AWARE_TIME_REQUIRED')
        return value.astimezone(timezone.utc)

    @staticmethod
    async def _head(session):
        return (await session.execute(select(InventoryRolloutConfigModel.version)
            .order_by(InventoryRolloutConfigModel.version.desc()).limit(1))).scalar_one_or_none()

    @staticmethod
    def _expire(row, head, now):
        # Rejections remain audit facts; pending/approved records become unusable
        # at TTL or on a new version. No background task or config write.
        if row.approval_status in ('PENDING_REVIEW', 'APPROVED'):
            if row.rollout_version != head:
                row.approval_status, row.expired_reason = 'EXPIRED', 'VERSION_REPLACED'
            elif now >= datetime.fromisoformat(row.expires_at):
                row.approval_status, row.expired_reason = 'EXPIRED', 'TTL'

    async def request_review(self, *, rollout_version: int, requested_by: str):
        version, actor = validate_version(rollout_version), label(requested_by)
        # Caller cannot directly nominate guard_decision or supply timing samples.
        verdict = await self.guard.evaluate(version=version)
        if not isinstance(verdict, InventoryRolloutGuardResult):
            raise TypeError('APPROVAL_GUARD_RESULT_REQUIRED')
        if verdict.version != version or verdict.current_version != version:
            raise RolloutApprovalError('APPROVAL_VERSION_NOT_CURRENT')
        now = self._now()
        candidate = InventoryRolloutApproval(approval_id=uuid4().hex, rollout_version=version,
            guard_decision=verdict.decision, approval_status='PENDING_REVIEW', requested_by=actor,
            created_at=now, expires_at=now+timedelta(seconds=self.ttl_seconds), guard_snapshot=verdict)
        async with self.repository.database.session_factory() as session:
            await session.execute(text('BEGIN IMMEDIATE'))
            if await self._head(session) != version:
                raise RolloutApprovalError('APPROVAL_VERSION_NOT_CURRENT')
            values = candidate.model_dump(exclude={'guard_snapshot'})
            for key in ('created_at', 'expires_at'):
                values[key] = values[key].isoformat()
            session.add(InventoryRolloutApprovalModel(**values, guard_snapshot=verdict.model_dump_json()))
            await session.commit()
        return candidate

    async def get(self, approval_id: str):
        approval_id = label(approval_id)
        async with self.repository.database.session_factory() as session:
            await session.execute(text('BEGIN IMMEDIATE'))
            row = await session.get(InventoryRolloutApprovalModel, approval_id)
            if row is None:
                raise RolloutApprovalError('APPROVAL_NOT_FOUND')
            record(row)  # Validate persisted payload before applying transitions.
            self._expire(row, await self._head(session), self._now())
            result = record(row)
            await session.commit()
        return result

    async def review(self, approval_id: str, *, approval_status: str, reviewer: str):
        approval_id, reviewer = label(approval_id), label(reviewer)
        if approval_status not in ('APPROVED', 'REJECTED'):
            raise RolloutApprovalError('APPROVAL_REVIEW_STATUS_INVALID')
        initial = await self.get(approval_id)
        # Only approvals need a fresh, automatically recorded Guard assessment.
        verdict = None
        if approval_status == 'APPROVED' and initial.approval_status == 'PENDING_REVIEW':
            verdict = await self.guard.evaluate(version=initial.rollout_version)
            if not isinstance(verdict, InventoryRolloutGuardResult):
                raise TypeError('APPROVAL_GUARD_RESULT_REQUIRED')
            if verdict.version != initial.rollout_version:
                raise RolloutApprovalError('APPROVAL_GUARD_VERSION_MISMATCH')
        blocked = False
        async with self.repository.database.session_factory() as session:
            await session.execute(text('BEGIN IMMEDIATE'))
            row = await session.get(InventoryRolloutApprovalModel, approval_id)
            if row is None:
                raise RolloutApprovalError('APPROVAL_NOT_FOUND')
            record(row)
            now = self._now()
            self._expire(row, await self._head(session), now)
            if row.approval_status == 'PENDING_REVIEW':
                if verdict is not None:
                    row.guard_decision = verdict.decision
                    row.guard_snapshot = verdict.model_dump_json()
                    blocked = verdict.decision != 'SAFE_TO_INCREASE' or verdict.current_version != row.rollout_version
                if not blocked:
                    row.approval_status = approval_status
                    row.reviewer, row.reviewed_at = reviewer, now.isoformat()
            elif row.approval_status != 'EXPIRED' and (row.approval_status != approval_status or row.reviewer != reviewer):
                raise RolloutApprovalError('APPROVAL_ALREADY_REVIEWED')
            result = record(row)
            await session.commit()
        if blocked:
            raise RolloutApprovalError('APPROVAL_GUARD_NOT_SAFE')
        return result
