"""SQLite-only runtime simulation: no agents, networking, deployment driver or DDL."""
from datetime import datetime,timezone
from typing import Annotated,Callable
from uuid import uuid4

from pydantic import Field,TypeAdapter
from sqlalchemy import select,text

from models.inventory_deployment_schema import (
    DeploymentApply,DeploymentApplyModel,DeploymentAudit,DeploymentAuditModel,
    InventoryRuntimeModel,InventoryRuntimeSnapshot,InventoryDeploymentStatus,
)
from models.inventory_rollout_config import InventoryRolloutConfigModel,RolloutConfigSnapshot
from services.inventory_rollout_approval import label
from services.inventory_rollout_repository import snapshot,validate_version


class DeploymentIdempotencyConflict(ValueError):
    pass


def runtime_record(row,environment):
    if row is None: return InventoryRuntimeSnapshot(environment=environment)
    return InventoryRuntimeSnapshot(environment=row.environment,runtime_revision=row.runtime_revision,
        applied_version=row.applied_version,last_apply_id=row.last_apply_id,
        applied_config=RolloutConfigSnapshot.model_validate_json(row.applied_config))


def apply_record(row):
    return DeploymentApply(**{k:datetime.fromisoformat(row.created_at) if k=='created_at' else getattr(row,k)
        for k in DeploymentApply.model_fields})


class InventoryDeploymentAdapter:
    def __init__(self,repository,*,clock:Callable[[],datetime] | None=None):
        if repository.database.engine.dialect.name!='sqlite': raise ValueError('DEPLOYMENT_SQLITE_REQUIRED')
        self.repository = repository
        self.clock = clock if clock is not None else lambda:datetime.now(timezone.utc)

    def _now(self):
        value = self.clock()
        if not isinstance(value,datetime) or value.tzinfo is None or value.utcoffset() is None:
            raise ValueError('DEPLOYMENT_AWARE_TIME_REQUIRED')
        return value.astimezone(timezone.utc)

    async def apply(self,*,environment:str,config_version:int,idempotency_key:str,
                    expected_runtime_revision:int,actor:str) -> DeploymentApply:
        environment,key,actor = label(environment),label(idempotency_key),label(actor)
        version,expected = validate_version(config_version),validate_version(expected_runtime_revision)
        async with self.repository.database.session_factory() as session:
            await session.execute(text('BEGIN IMMEDIATE'))
            prior = (await session.execute(select(DeploymentApplyModel).where(
                DeploymentApplyModel.environment==environment,DeploymentApplyModel.idempotency_key==key))).scalar_one_or_none()
            if prior:
                if (prior.requested_version,prior.expected_runtime_revision,prior.actor)!=(version,expected,actor):
                    raise DeploymentIdempotencyConflict('DEPLOYMENT_IDEMPOTENCY_CONFLICT')
                return apply_record(prior)  # Immutable receipt replay, not current Runtime evidence.
            row = await session.get(InventoryRuntimeModel,environment)
            runtime = runtime_record(row,environment)
            head_row = (await session.execute(select(InventoryRolloutConfigModel)
                .order_by(InventoryRolloutConfigModel.version.desc()).limit(1))).scalar_one_or_none()
            target_row = await session.get(InventoryRolloutConfigModel,version)
            config = snapshot(target_row) if target_row else None
            code = None
            if config is None: code = 'DEPLOYMENT_CONFIG_NOT_FOUND'
            elif head_row is None or version!=head_row.version: code = 'DEPLOYMENT_CONFIG_NOT_CURRENT'
            elif config.state=='CANARY': code = 'DEPLOYMENT_CANARY_NOT_SUPPORTED'
            elif runtime.runtime_revision!=expected: code = 'DEPLOYMENT_RUNTIME_REVISION_CONFLICT'
            elif runtime.applied_version is not None and version<=runtime.applied_version:
                code = 'DEPLOYMENT_VERSION_ALREADY_APPLIED'
            now = self._now()
            receipt = DeploymentApply(apply_id=uuid4().hex,environment=environment,idempotency_key=key,
                requested_version=version,expected_runtime_revision=expected,before_revision=runtime.runtime_revision,
                after_revision=runtime.runtime_revision if code else runtime.runtime_revision+1,
                before_version=runtime.applied_version,after_version=runtime.applied_version if code else version,
                apply_status='FAILED' if code else 'SIMULATED_APPLIED',actor=actor,created_at=now,error_code=code)
            values = receipt.model_dump(); values['created_at'] = now.isoformat()
            session.add(DeploymentApplyModel(**values))
            await session.flush()
            if code is None:
                if row is None:
                    row = InventoryRuntimeModel(environment=environment)
                    session.add(row)
                row.runtime_revision,row.applied_version = receipt.after_revision,version
                row.applied_config,row.last_apply_id = config.model_dump_json(),receipt.apply_id
                await session.flush()
            session.add(DeploymentAuditModel(audit_id=uuid4().hex,apply_id=receipt.apply_id,
                action='APPLY_FAILED' if code else 'APPLIED',actor=actor,created_at=now.isoformat(),error_code=code))
            # Runtime + receipt + audit in one transaction: no external side effects.
            await session.commit()
            return receipt

    async def runtime(self,environment:str):
        environment = label(environment)
        async with self.repository.database.session_factory() as session:
            return runtime_record(await session.get(InventoryRuntimeModel,environment),environment)

    async def status(self,environment:str):
        environment = label(environment)
        async with self.repository.database.session_factory() as session:
            await session.execute(text('BEGIN'))
            head_row = (await session.execute(select(InventoryRolloutConfigModel)
                .order_by(InventoryRolloutConfigModel.version.desc()).limit(1))).scalar_one_or_none()
            head = snapshot(head_row) if head_row else None
            runtime = runtime_record(await session.get(InventoryRuntimeModel,environment),environment)
            if head is None: state = 'CONFIG_MISSING'
            elif runtime.applied_version is None: state = 'UNINITIALIZED'
            else:
                receipt_row = await session.get(DeploymentApplyModel,runtime.last_apply_id)
                receipt = apply_record(receipt_row) if receipt_row else None
                if (receipt is None or receipt.apply_status!='SIMULATED_APPLIED' or receipt.environment!=environment
                        or receipt.after_version!=runtime.applied_version or receipt.after_revision!=runtime.runtime_revision):
                    state = 'EVIDENCE_MISMATCH'
                elif runtime.applied_version!=head.version: state = 'VERSION_MISMATCH'
                elif runtime.applied_config!=head: state = 'CONTENT_MISMATCH'
                else: state = 'ALIGNED'
            return InventoryDeploymentStatus(environment=environment,config_version=head.version if head else None,
                runtime=runtime,in_sync=state=='ALIGNED',status=state)

    async def history(self,*,environment:str,limit:int=100):
        environment = label(environment)
        limit = TypeAdapter(Annotated[int,Field(ge=1,le=1000)]).validate_python(limit,strict=True)
        async with self.repository.database.session_factory() as session:
            rows = (await session.execute(select(DeploymentApplyModel).where(DeploymentApplyModel.environment==environment)
                .order_by(DeploymentApplyModel.created_at.desc(),DeploymentApplyModel.apply_id).limit(limit))).scalars()
            return tuple(apply_record(row) for row in rows)

    async def audit(self,apply_id:str):
        apply_id = label(apply_id)
        async with self.repository.database.session_factory() as session:
            rows = (await session.execute(select(DeploymentAuditModel).where(DeploymentAuditModel.apply_id==apply_id))).scalars()
            return tuple(DeploymentAudit(**{k:datetime.fromisoformat(row.created_at) if k=='created_at' else getattr(row,k)
                for k in DeploymentAudit.model_fields}) for row in rows)
