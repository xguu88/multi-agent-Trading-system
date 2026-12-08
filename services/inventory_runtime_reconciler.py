"""Snapshot detection + deduplicated audit ONLY. No apply/rollback/repair/DDL."""
from datetime import datetime,timezone
from hashlib import sha256
import json
from typing import Annotated,Callable

from pydantic import Field,TypeAdapter,ValidationError
from sqlalchemy import select,text

from models.inventory_deployment_schema import DeploymentApplyModel,InventoryRuntimeModel
from models.inventory_rollout_config import InventoryRolloutConfigModel
from models.inventory_runtime_reconciliation_schema import (
    ReconciliationDetails,ReconciliationResult,ReconciliationAudit,
    InventoryRuntimeReconciliationModel,InventoryRuntimeReconciliationAuditModel,
)
from services.inventory_deployment_adapter import runtime_record,apply_record
from services.inventory_rollout_approval import label
from services.inventory_rollout_repository import snapshot


def nonnegative_integer(value):
    return value if type(value) is int and value>=0 else None


def signature(row):
    if row is None: return None
    # Full source content is hashed in memory for deduplication, never stored in
    # details/audit. Include invalid payload changes without silently coercing it.
    values = [(column.name,type(getattr(row,column.name)).__name__,repr(getattr(row,column.name)))
        for column in row.__table__.columns]
    return sha256(json.dumps(values,ensure_ascii=True,separators=(',',':')).encode()).hexdigest()


def result_record(row):
    return ReconciliationResult(**{key:ReconciliationDetails.model_validate_json(row.details_snapshot)
        if key=='details_snapshot' else datetime.fromisoformat(row.created_at) if key=='created_at'
        else getattr(row,key) for key in ReconciliationResult.model_fields})


class RuntimeReconciler:
    def __init__(self,repository,*,clock:Callable[[],datetime] | None=None):
        if repository.database.engine.dialect.name!='sqlite': raise ValueError('RECONCILIATION_SQLITE_REQUIRED')
        self.repository = repository
        self.clock = clock if clock is not None else lambda:datetime.now(timezone.utc)

    def _now(self):
        value = self.clock()
        if not isinstance(value,datetime) or value.tzinfo is None or value.utcoffset() is None:
            raise ValueError('RECONCILIATION_AWARE_TIME_REQUIRED')
        return value.astimezone(timezone.utc)

    async def _observe(self,session,environment):
        head_row = (await session.execute(select(InventoryRolloutConfigModel)
            .order_by(InventoryRolloutConfigModel.version.desc()).limit(1))).scalar_one_or_none()
        runtime_row = await session.get(InventoryRuntimeModel,environment)
        # Revisions are monotonically assigned by Stage4.15 per environment.
        latest = (await session.execute(select(DeploymentApplyModel).where(
            DeploymentApplyModel.environment==environment,DeploymentApplyModel.apply_status=='SIMULATED_APPLIED')
            .order_by(DeploymentApplyModel.after_revision.desc(),DeploymentApplyModel.created_at.desc(),DeploymentApplyModel.apply_id.desc())
            .limit(1))).scalar_one_or_none()
        linked = await session.get(DeploymentApplyModel,runtime_row.last_apply_id) if runtime_row else None
        config_version = nonnegative_integer(head_row.version) if head_row else None
        runtime_version = nonnegative_integer(runtime_row.applied_version) if runtime_row else None
        revision = nonnegative_integer(runtime_row.runtime_revision) if runtime_row else None
        head,runtime,evidence = None,None,None
        state,reason,kind = 'ALIGNED','RECONCILIATION_ALIGNED',None
        if head_row is None:
            state,reason,kind = 'CONFIG_MISSING','RECONCILIATION_CONFIG_MISSING','CONFIG_MISSING'
        else:
            if head_row.enabled not in (0,1):
                state,reason,kind = 'DRIFT','RECONCILIATION_CONFIG_SCHEMA_INVALID','CONFIG_SCHEMA'
            else:
                try: head = snapshot(head_row)
                except ValidationError:
                    state,reason,kind = 'DRIFT','RECONCILIATION_CONFIG_SCHEMA_INVALID','CONFIG_SCHEMA'
            if kind is None:
                if runtime_row is None:
                    state,reason,kind = 'MISSING_RUNTIME','RECONCILIATION_RUNTIME_MISSING','RUNTIME_MISSING'
                else:
                    try: runtime = runtime_record(runtime_row,environment)
                    except ValidationError:
                        state = 'CONTENT_MISMATCH' if runtime_version==config_version and revision is not None and revision>=1 else 'DRIFT'
                        reason,kind = 'RECONCILIATION_RUNTIME_SCHEMA_INVALID','RUNTIME_SCHEMA'
            if kind is None:
                if linked is None:
                    state,reason,kind = 'EVIDENCE_MISMATCH','RECONCILIATION_APPLY_MISSING','EVIDENCE'
                else:
                    # The conversion boundary parses stored ISO date text. Date
                    # parse/Schema failures are known payload faults, not SQL errors.
                    try: evidence = apply_record(linked)
                    except (ValidationError,ValueError):
                        state,reason,kind = 'EVIDENCE_MISMATCH','RECONCILIATION_APPLY_SCHEMA_INVALID','EVIDENCE'
                    if kind is None:
                        for mismatch,code in (
                            (evidence.apply_status!='SIMULATED_APPLIED','RECONCILIATION_APPLY_NOT_SUCCESSFUL'),
                            (evidence.environment!=environment,'RECONCILIATION_APPLY_ENVIRONMENT_MISMATCH'),
                            (evidence.after_version!=runtime_version,'RECONCILIATION_APPLY_VERSION_MISMATCH'),
                            (evidence.after_revision!=revision,'RECONCILIATION_APPLY_REVISION_MISMATCH'),
                            (latest is None or latest.apply_id!=linked.apply_id,'RECONCILIATION_APPLY_NOT_LATEST_SUCCESS')):
                            if mismatch:
                                state,reason,kind = 'EVIDENCE_MISMATCH',code,'EVIDENCE'
                                break
            if kind is None:
                if runtime_version<config_version:
                    state,reason,kind = 'STALE_VERSION','RECONCILIATION_RUNTIME_VERSION_BEHIND','VERSION'
                elif runtime_version>config_version:
                    state,reason,kind = 'DRIFT','RECONCILIATION_RUNTIME_VERSION_AHEAD','VERSION'
                elif runtime.applied_config!=head:
                    state,reason,kind = 'CONTENT_MISMATCH','RECONCILIATION_CONTENT_DIFFERENT','CONTENT'
        details = ReconciliationDetails(environment=environment,config_version=config_version,
            runtime_version=runtime_version,runtime_revision=revision,
            apply_version=nonnegative_integer(linked.after_version) if linked else None,
            apply_revision=nonnegative_integer(linked.after_revision) if linked else None,
            mismatch_types=(kind,) if kind else ())
        fingerprint = dict(details=details.model_dump(),status=state,reason_code=reason,
            config_signature=signature(head_row),runtime_signature=signature(runtime_row),
            linked_apply_signature=signature(linked),latest_success_signature=signature(latest))
        key = sha256(json.dumps(fingerprint,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        return ReconciliationResult(reconciliation_id=key,environment=environment,config_version=config_version,
            runtime_version=runtime_version,runtime_revision=revision,status=state,reason_code=reason,
            details_snapshot=details,created_at=self._now())

    async def reconcile(self,environment:str):
        environment = label(environment)
        async with self.repository.database.session_factory() as session:
            await session.execute(text('BEGIN'))
            observed = await self._observe(session,environment)
            # Close the deferred read snapshot before acquiring the writer lock;
            # two engines cannot both upgrade SHARED locks into write locks safely.
            # The observation is historical evidence of THIS read snapshot, not
            # an assertion that sources cannot change before audit persistence.
            await session.commit()
            await session.execute(text('BEGIN IMMEDIATE'))
            existing = await session.get(InventoryRuntimeReconciliationModel,observed.reconciliation_id)
            if existing:
                audit = await session.get(InventoryRuntimeReconciliationAuditModel,observed.reconciliation_id)
                if audit is None or (audit.environment,audit.status,audit.reason_code,audit.created_at)!=(existing.environment,existing.status,existing.reason_code,existing.created_at):
                    raise ValueError('RECONCILIATION_AUDIT_INCONSISTENT')
                persisted = result_record(existing)
                if persisted.model_dump(exclude={'created_at'})!=observed.model_dump(exclude={'created_at'}):
                    raise ValueError('RECONCILIATION_RECORD_INCONSISTENT')
                return persisted
            values = observed.model_dump(exclude={'details_snapshot'})
            values['created_at'] = observed.created_at.isoformat()
            session.add(InventoryRuntimeReconciliationModel(**values,details_snapshot=observed.details_snapshot.model_dump_json()))
            await session.flush()
            session.add(InventoryRuntimeReconciliationAuditModel(audit_id=observed.reconciliation_id,
                environment=environment,status=observed.status,reason_code=observed.reason_code,
                created_at=observed.created_at.isoformat()))
            await session.commit()
            return observed

    async def history(self,environment:str,*,limit:int=100):
        environment = label(environment)
        limit = TypeAdapter(Annotated[int,Field(ge=1,le=1000)]).validate_python(limit,strict=True)
        async with self.repository.database.session_factory() as session:
            rows = (await session.execute(select(InventoryRuntimeReconciliationModel)
                .where(InventoryRuntimeReconciliationModel.environment==environment)
                .order_by(InventoryRuntimeReconciliationModel.created_at.desc(),InventoryRuntimeReconciliationModel.reconciliation_id)
                .limit(limit))).scalars()
            return tuple(result_record(row) for row in rows)

    async def audit(self,environment:str,*,limit:int=100):
        environment = label(environment)
        limit = TypeAdapter(Annotated[int,Field(ge=1,le=1000)]).validate_python(limit,strict=True)
        async with self.repository.database.session_factory() as session:
            rows = (await session.execute(select(InventoryRuntimeReconciliationAuditModel)
                .where(InventoryRuntimeReconciliationAuditModel.environment==environment)
                .order_by(InventoryRuntimeReconciliationAuditModel.created_at.desc(),InventoryRuntimeReconciliationAuditModel.audit_id)
                .limit(limit))).scalars()
            return tuple(ReconciliationAudit(**{k:datetime.fromisoformat(row.created_at) if k=='created_at' else getattr(row,k)
                for k in ReconciliationAudit.model_fields}) for row in rows)
