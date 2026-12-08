"""Explicit recorder. No DDL, clocks supplied by rollout execution, no worker."""
from sqlalchemy import text

from models.inventory_rollout_config import InventoryRolloutConfigModel
from models.inventory_shadow_observation import InventoryShadowObservation, InventoryShadowObservationModel
from services.inventory_rollout_repository import timestamp, validate_version


class ShadowObservationConflict(ValueError):
    pass


class InventoryShadowRecorder:
    def __init__(self, metrics):
        self.metrics = metrics

    async def start(self, *, observation_id: str, version: int):
        candidate = InventoryShadowObservation(observation_id=observation_id, version=version,
            outcome='START', started_at=timestamp())
        async with self.metrics.repository.database.session_factory() as session:
            await session.execute(text('BEGIN IMMEDIATE'))
            if await session.get(InventoryRolloutConfigModel, version) is None:
                raise ValueError('SHADOW_CONFIG_VERSION_UNKNOWN')
            existing = await session.get(InventoryShadowObservationModel, observation_id)
            if existing:
                if existing.version != version or existing.outcome != 'START':
                    raise ShadowObservationConflict('SHADOW_START_CONFLICT')
                return False
            session.add(InventoryShadowObservationModel(**candidate.model_dump()))
            await session.commit()
            return True

    async def finish(self, report, *, observation_id: str, version: int):
        validate_version(version)
        if not report.shadow_executed or report.shadow_latency_ms is None:
            raise ValueError('SHADOW_EXECUTION_EVIDENCE_REQUIRED')
        if report.control_revision != version:
            raise ValueError('SHADOW_VERSION_MISMATCH')
        outcome = ('TIMEOUT' if report.outcome == 'SHADOW_TIMEOUT' else
            'SUCCESS' if report.outcome == 'COMPLETED' else 'FAILED')
        async with self.metrics.repository.database.session_factory() as session:
            await session.execute(text('BEGIN IMMEDIATE'))
            row = await session.get(InventoryShadowObservationModel, observation_id)
            if row is None:
                raise ShadowObservationConflict('SHADOW_START_MISSING')
            candidate = InventoryShadowObservation(observation_id=observation_id, version=version,
                outcome=outcome, latency_ms=report.shadow_latency_ms,
                started_at=row.started_at, finished_at=timestamp())
            if row.version != version:
                raise ShadowObservationConflict('SHADOW_VERSION_CONFLICT')
            if row.outcome != 'START':
                if row.outcome != outcome or row.latency_ms != candidate.latency_ms:
                    raise ShadowObservationConflict('SHADOW_TERMINAL_CONFLICT')
            else:
                row.outcome = outcome
                row.latency_ms = candidate.latency_ms
                row.finished_at = candidate.finished_at
            # Atomic terminal lifecycle + metric receipt; a failed receipt leaves
            # START durable, preventing a false completed/safe observation.
            inserted = await self.metrics.record_in_session(session, report,
                version=version, observation_id=observation_id)
            await session.commit()
            return inserted

    async def get(self, observation_id: str):
        async with self.metrics.repository.database.session_factory() as session:
            row = await session.get(InventoryShadowObservationModel, observation_id)
            if row is None: return None
            return InventoryShadowObservation(**{name: getattr(row, name)
                for name in InventoryShadowObservation.model_fields})
