"""Opt-in development facade. Durable intent is NOT production traffic control."""
from uuid import uuid4

from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError

from models.inventory_rollout_config import InventoryControlPlaneResult
from models.inventory_rollout_schemas import InventoryRolloutConfig
from services.inventory_rollout_repository import RolloutNotInitialized
from services.inventory_rollout_service import InventoryRolloutService
from services.inventory_shadow_recorder import InventoryShadowRecorder


class InventoryRolloutControlPlane:
    def __init__(self, repository, metrics, primary_agent, shadow_agent, *, bucket_provider=None, recorder=None):
        self.repository, self.metrics = repository, metrics
        self.primary_agent, self.shadow_agent = primary_agent, shadow_agent
        self.bucket_provider = bucket_provider
        self.recorder = recorder if recorder is not None else InventoryShadowRecorder(metrics)

    async def run(self, products, *, sample_key: str):
        errors = []
        config = None
        try:
            config = await self.repository.get_config()
        except (SQLAlchemyError, RolloutNotInitialized, ValidationError):
            errors.append('ROLLOUT_CONFIG_UNAVAILABLE')
        effective = 'SHADOW' if config and config.state == 'SHADOW' else 'OFF'
        if config and config.state == 'CANARY':
            errors.append('ROLLOUT_CANARY_NOT_ENABLED_IN_DEVELOPMENT')
        local = InventoryRolloutConfig(enabled=effective == 'SHADOW',
            percentage=config.percentage if effective == 'SHADOW' else 0,
            shadow_timeout_ms=config.shadow_timeout_ms if config else 5000)
        observation_id = uuid4().hex
        started = False
        async def start():
            nonlocal started
            try:
                await self.recorder.start(observation_id=observation_id, version=config.version)
                started = True
            except SQLAlchemyError:
                errors.append('ROLLOUT_OBSERVATION_START_NOT_SAVED')
        controller = InventoryRolloutService(self.primary_agent, self.shadow_agent,
            config=local, bucket_provider=self.bucket_provider, shadow_start=start)
        report = await controller.run(products, sample_key=sample_key)
        saved = False
        if config is not None:
            # Bind the observation to the durable revision actually used, not the
            # fresh local controller's zero revision or a later config revision.
            report = report.model_copy(update={'control_revision': config.version})
            try:
                if report.shadow_executed and started:
                    await self.recorder.finish(report, version=config.version, observation_id=observation_id)
                else:
                    await self.metrics.record(report, version=config.version, observation_id=observation_id)
                saved = True
            except SQLAlchemyError:
                errors.append('ROLLOUT_METRICS_NOT_SAVED')
        return InventoryControlPlaneResult(report=report, config_version=config.version if config else None,
            configured_state=config.state if config else 'OFF', effective_state=effective,
            metrics_saved=saved, observation_id=observation_id if report.shadow_executed else None,
            observation_saved=bool(report.shadow_executed and started and saved), error_codes=tuple(errors))
