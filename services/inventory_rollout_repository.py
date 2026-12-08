"""Explicit SQLite repository; no DDL, default URL, migration, or production wiring."""
from datetime import datetime, timezone

from pydantic import TypeAdapter
from sqlalchemy import select, text

from models.inventory_rollout_config import InventoryRolloutConfigModel, RolloutConfigSnapshot, RolloutSettings


class RolloutVersionConflict(ValueError):
    pass


class RolloutNotInitialized(RuntimeError):
    pass


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def validate_version(version):
    value = TypeAdapter(int).validate_python(version, strict=True)
    if value < 0:
        raise ValueError('ROLLOUT_VERSION_NEGATIVE')
    return value


def snapshot(row):
    if row.enabled not in (0, 1):
        raise ValueError('ROLLOUT_STORED_ENABLED_INVALID')
    return RolloutConfigSnapshot(version=row.version, enabled=bool(row.enabled),
        percentage=row.percentage, state=row.state, shadow_timeout_ms=row.shadow_timeout_ms,
        actor=row.actor, created_at=row.created_at)


class InventoryRolloutRepository:
    def __init__(self, database):
        if database.engine.dialect.name != 'sqlite':
            raise ValueError('ROLLOUT_SQLITE_REQUIRED')
        self.database = database

    @staticmethod
    async def _head(session):
        return (await session.execute(select(InventoryRolloutConfigModel)
            .order_by(InventoryRolloutConfigModel.version.desc()).limit(1))).scalar_one_or_none()

    async def initialize(self):
        """Persist OFF only in already explicitly-created isolated tables."""
        async with self.database.session_factory() as session:
            await session.execute(text('BEGIN IMMEDIATE'))
            head = await self._head(session)
            if head is None:
                head = InventoryRolloutConfigModel(version=0, actor='bootstrap', created_at=timestamp(),
                    enabled=0, percentage=0, state='OFF', shadow_timeout_ms=5000)
                session.add(head)
            await session.commit()
            return snapshot(head)

    async def get_config(self):
        async with self.database.session_factory() as session:
            head = await self._head(session)
            if head is None:
                raise RolloutNotInitialized('ROLLOUT_NOT_INITIALIZED')
            return snapshot(head)

    async def update(self, settings: RolloutSettings, *, expected_version: int, actor: str):
        expected_version = validate_version(expected_version)
        if not isinstance(settings, RolloutSettings):
            raise TypeError('ROLLOUT_SETTINGS_REQUIRED')
        # Validate audit label and all data before starting a write transaction.
        candidate = RolloutConfigSnapshot(**settings.model_dump(), version=expected_version + 1,
            actor=actor, created_at=timestamp())
        async with self.database.session_factory() as session:
            await session.execute(text('BEGIN IMMEDIATE'))
            head = await self._head(session)
            if head is None:
                raise RolloutNotInitialized('ROLLOUT_NOT_INITIALIZED')
            if head.version != expected_version:
                raise RolloutVersionConflict('ROLLOUT_VERSION_CONFLICT')
            values = candidate.model_dump()
            values['enabled'] = int(candidate.enabled)
            session.add(InventoryRolloutConfigModel(**values))
            await session.commit()
        return candidate

    async def rollback(self, *, expected_version: int, actor: str):
        return await self.update(RolloutSettings(), expected_version=expected_version, actor=actor)

    async def history(self):
        async with self.database.session_factory() as session:
            rows = (await session.execute(select(InventoryRolloutConfigModel)
                .order_by(InventoryRolloutConfigModel.version))).scalars().all()
            return tuple(snapshot(row) for row in rows)
