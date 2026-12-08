"""Atomic config + receipt simulation. No API/Redis/worker/agent integration."""
from datetime import datetime, timezone
from typing import Annotated, Callable
from uuid import uuid4

from pydantic import Field, TypeAdapter, ValidationError
from sqlalchemy import select, text

from models.inventory_rollout_approval_schema import InventoryRolloutApprovalModel
from models.inventory_rollout_config import InventoryRolloutConfigModel, RolloutConfigSnapshot
from models.inventory_rollout_execution_schema import InventoryRolloutExecution, InventoryRolloutExecutionModel
from services.inventory_rollout_approval import label, record as approval_record
from services.inventory_rollout_repository import snapshot


def execution_record(row):
    return InventoryRolloutExecution(**{key: datetime.fromisoformat(row.created_at) if key=='created_at'
        else getattr(row,key) for key in InventoryRolloutExecution.model_fields})


class InventoryRolloutExecutor:
    def __init__(self, repository, *, clock: Callable[[],datetime] | None = None):
        if repository.database.engine.dialect.name != 'sqlite':
            raise ValueError('EXECUTION_SQLITE_REQUIRED')
        self.repository = repository
        self.clock = clock if clock is not None else lambda: datetime.now(timezone.utc)

    def _now(self):
        value = self.clock()
        if not isinstance(value,datetime) or value.tzinfo is None or value.utcoffset() is None:
            raise ValueError('EXECUTION_AWARE_TIME_REQUIRED')
        return value.astimezone(timezone.utc)

    async def execute(self, approval_id: str, *, percentage: int, actor: str) -> InventoryRolloutExecution:
        approval_id,actor = label(approval_id),label(actor)
        percentage = TypeAdapter(Annotated[int,Field(ge=0,le=100)]).validate_python(percentage,strict=True)
        async with self.repository.database.session_factory() as session:
            await session.execute(text('BEGIN IMMEDIATE'))
            # A successful receipt is a replay, not a new execution: never reapply
            # even if the head has since moved or the original approval expired.
            prior = (await session.execute(select(InventoryRolloutExecutionModel).where(
                InventoryRolloutExecutionModel.approval_id==approval_id,
                InventoryRolloutExecutionModel.execution_status=='SIMULATED_APPLIED'))).scalar_one_or_none()
            if prior and prior.requested_percentage==percentage and prior.actor==actor:
                return execution_record(prior)
            now = self._now()
            head_row = (await session.execute(select(InventoryRolloutConfigModel)
                .order_by(InventoryRolloutConfigModel.version.desc()).limit(1))).scalar_one_or_none()
            head = snapshot(head_row) if head_row else None
            approval_row = await session.get(InventoryRolloutApprovalModel,approval_id)
            approval = None
            code = None
            if prior: code = 'EXECUTION_APPROVAL_ALREADY_USED'
            elif approval_row is None: code = 'EXECUTION_APPROVAL_NOT_FOUND'
            else:
                try:
                    approval = approval_record(approval_row)
                except ValidationError:
                    code = 'EXECUTION_APPROVAL_INVALID'
                if approval is not None:
                    if approval.approval_status!='APPROVED': code = 'EXECUTION_NOT_APPROVED'
                    elif now>=approval.expires_at: code = 'EXECUTION_APPROVAL_EXPIRED'
                    elif head is None or approval.rollout_version!=head.version: code = 'EXECUTION_VERSION_MISMATCH'
                    elif approval.guard_decision!='SAFE_TO_INCREASE' or approval.guard_snapshot.current_version!=approval.rollout_version:
                        code = 'EXECUTION_GUARD_NOT_SAFE'
                    elif head.state!='SHADOW' or not head.enabled: code = 'EXECUTION_SHADOW_ONLY'
                    elif percentage==head.percentage: code = 'EXECUTION_PERCENTAGE_UNCHANGED'
            target = None
            if code is None:
                # Construct the same revision contract as Repository.update, but
                # share this transaction with the execution receipt, not a second
                # standalone update/commit that could leave history missing.
                target = RolloutConfigSnapshot(**{**head.model_dump(), 'percentage':percentage,
                    'version':head.version+1,'actor':actor,'created_at':now.isoformat()})
                values = target.model_dump()
                values['enabled'] = int(target.enabled)
                session.add(InventoryRolloutConfigModel(**values))
                await session.flush()
            result = InventoryRolloutExecution(execution_id=uuid4().hex,approval_id=approval_id,
                execution_status='FAILED' if code else 'SIMULATED_APPLIED',
                source_version=head.version if head else None,target_version=target.version if target else None,
                previous_percentage=head.percentage if head else None,requested_percentage=percentage,
                actor=actor,created_at=now,error_code=code)
            values = result.model_dump()
            values['created_at'] = now.isoformat()
            session.add(InventoryRolloutExecutionModel(**values))
            await session.commit()
            return result

    async def history(self, *, approval_id: str | None = None, limit: int = 100):
        limit = TypeAdapter(Annotated[int,Field(ge=1,le=1000)]).validate_python(limit,strict=True)
        statement = select(InventoryRolloutExecutionModel).order_by(
            InventoryRolloutExecutionModel.created_at.desc(),InventoryRolloutExecutionModel.execution_id).limit(limit)
        if approval_id is not None:
            statement = statement.where(InventoryRolloutExecutionModel.approval_id==label(approval_id))
        async with self.repository.database.session_factory() as session:
            return tuple(execution_record(row) for row in (await session.execute(statement)).scalars())
