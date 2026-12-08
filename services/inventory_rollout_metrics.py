"""Idempotent, durable count-only observations; never stores agent/user payloads."""
from typing import Annotated

from pydantic import Field, TypeAdapter
from sqlalchemy import func, select, text

from models.inventory_rollout_config import InventoryRolloutConfigModel, InventoryRolloutMetricModel, RolloutCounters
from models.inventory_rollout_schemas import InventoryRolloutResult
from services.inventory_rollout_repository import timestamp, validate_version


class RolloutObservationConflict(ValueError):
    pass


class InventoryRolloutMetrics:
    def __init__(self, repository):
        self.repository = repository

    @staticmethod
    def counters(report: InventoryRolloutResult):
        return RolloutCounters(shadow_total=int(report.shadow_executed),
            match=sum(c.match for c in report.comparisons),
            mismatch=sum(not c.match for c in report.comparisons),
            timeout=int(report.outcome == 'SHADOW_TIMEOUT'),
            unknown=sum(any(not o.present or o.status == 'unknown'
                for o in (c.primary, c.shadow)) for c in report.comparisons))

    async def record(self, report: InventoryRolloutResult, *, version: int, observation_id: str):
        async with self.repository.database.session_factory() as session:
            await session.execute(text('BEGIN IMMEDIATE'))
            inserted = await self.record_in_session(session, report, version=version, observation_id=observation_id)
            await session.commit()
            return inserted

    async def record_in_session(self, session, report: InventoryRolloutResult, *, version: int, observation_id: str):
        """Caller owns transaction: shared atomic boundary with shadow evidence."""
        version = validate_version(version)
        observation_id = TypeAdapter(Annotated[str, Field(min_length=1, max_length=64,
            pattern=r'^[A-Za-z0-9_.-]+$')]).validate_python(observation_id, strict=True)
        if not isinstance(report, InventoryRolloutResult):
            raise TypeError('ROLLOUT_REPORT_REQUIRED')
        if report.control_revision != version:
            raise ValueError('ROLLOUT_OBSERVATION_VERSION_MISMATCH')
        values = dict(version=version, outcome=report.outcome, **self.counters(report).model_dump())
        if await session.get(InventoryRolloutConfigModel, version) is None:
            raise ValueError('ROLLOUT_OBSERVATION_VERSION_UNKNOWN')
        existing = await session.get(InventoryRolloutMetricModel, observation_id)
        if existing is not None:
            if any(getattr(existing, key) != value for key, value in values.items()):
                raise RolloutObservationConflict('ROLLOUT_OBSERVATION_CONFLICT')
            return False
        session.add(InventoryRolloutMetricModel(observation_id=observation_id,
            created_at=timestamp(), **values))
        return True

    async def totals(self, *, version: int | None = None):
        if version is not None:
            version = validate_version(version)
        names = tuple(RolloutCounters.model_fields)
        statement = select(*(func.coalesce(func.sum(getattr(InventoryRolloutMetricModel, name)), 0)
            for name in names))
        if version is not None:
            statement = statement.where(InventoryRolloutMetricModel.version == version)
        async with self.repository.database.session_factory() as session:
            row = (await session.execute(statement)).one()
            return RolloutCounters(**dict(zip(names, row)))
