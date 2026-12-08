"""Atomic rollback simulation: restore execution.source_version as a NEW head."""
from datetime import datetime, timezone
from typing import Annotated, Callable
from uuid import uuid4

from pydantic import Field, TypeAdapter, ValidationError
from sqlalchemy import select, text

from models.inventory_rollout_config import InventoryRolloutConfigModel, RolloutConfigSnapshot
from models.inventory_rollout_execution_schema import InventoryRolloutExecutionModel
from models.inventory_rollout_rollback_schema import InventoryRolloutRollback, InventoryRolloutRollbackModel
from models.inventory_rollout_rollback_approval_schema import (
    InventoryRollbackProposalModel,InventoryRollbackApprovalAuditModel,RollbackProposalError,proposal_record,
)
from services.inventory_rollout_approval import label
from services.inventory_rollout_executor import execution_record
from services.inventory_rollout_repository import snapshot


def rollback_record(row):
    return InventoryRolloutRollback(**{key: datetime.fromisoformat(row.created_at) if key == 'created_at'
        else getattr(row, key) for key in InventoryRolloutRollback.model_fields})


class InventoryRolloutRollbackService:
    def __init__(self, repository, *, clock: Callable[[], datetime] | None = None):
        if repository.database.engine.dialect.name != 'sqlite':
            raise ValueError('ROLLBACK_SQLITE_REQUIRED')
        self.repository = repository
        self.clock = clock if clock is not None else lambda: datetime.now(timezone.utc)

    def _now(self):
        value = self.clock()
        if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
            raise ValueError('ROLLBACK_AWARE_TIME_REQUIRED')
        return value.astimezone(timezone.utc)

    async def rollback(self, execution_id: str, *, actor: str, proposal_id: str | None = None) -> InventoryRolloutRollback:
        execution_id, actor = label(execution_id), label(actor)
        if proposal_id is None:
            raise RollbackProposalError('ROLLBACK_APPROVAL_REQUIRED')
        proposal_id = label(proposal_id)
        async with self.repository.database.session_factory() as session:
            await session.execute(text('BEGIN IMMEDIATE'))
            proposal_row = await session.get(InventoryRollbackProposalModel,proposal_id)
            if proposal_row is None:
                raise RollbackProposalError('ROLLBACK_PROPOSAL_NOT_FOUND')
            proposal = proposal_record(proposal_row)
            if proposal.execution_id!=execution_id:
                raise RollbackProposalError('ROLLBACK_PROPOSAL_EXECUTION_MISMATCH')
            if proposal.approval_status!='APPROVED':
                raise RollbackProposalError('ROLLBACK_APPROVAL_NOT_APPROVED')
            if proposal.executed_rollback_id is not None:
                receipt = await session.get(InventoryRolloutRollbackModel,proposal.executed_rollback_id)
                if receipt is None or receipt.execution_id!=execution_id or receipt.actor!=actor or receipt.rollback_status!='SIMULATED_ROLLED_BACK':
                    raise RollbackProposalError('ROLLBACK_APPROVAL_CONSUMED')
                return rollback_record(receipt)
            now = self._now()
            if now>=proposal.expires_at:
                raise RollbackProposalError('ROLLBACK_PROPOSAL_EXPIRED')
            prior = (await session.execute(select(InventoryRolloutRollbackModel).where(
                InventoryRolloutRollbackModel.execution_id == execution_id,
                InventoryRolloutRollbackModel.rollback_status == 'SIMULATED_ROLLED_BACK'))).scalar_one_or_none()
            head_row = (await session.execute(select(InventoryRolloutConfigModel)
                .order_by(InventoryRolloutConfigModel.version.desc()).limit(1))).scalar_one_or_none()
            head = snapshot(head_row) if head_row else None
            execution_row = await session.get(InventoryRolloutExecutionModel, execution_id)
            execution, restore, code = None, None, None
            if prior:
                code = 'ROLLBACK_EXECUTION_ALREADY_ROLLED_BACK'
            elif execution_row is None:
                code = 'ROLLBACK_EXECUTION_NOT_FOUND'
            else:
                try:
                    execution = execution_record(execution_row)
                except ValidationError:
                    code = 'ROLLBACK_EXECUTION_INVALID'
                if execution is not None:
                    if execution.execution_status != 'SIMULATED_APPLIED':
                        code = 'ROLLBACK_EXECUTION_NOT_APPLIED'
                    elif head is None or head.version != execution.target_version:
                        code = 'ROLLBACK_HEAD_VERSION_MISMATCH'
                    else:
                        restore_row = await session.get(InventoryRolloutConfigModel, execution.source_version)
                        if restore_row is None:
                            code = 'ROLLBACK_TARGET_VERSION_NOT_FOUND'
                        else:
                            try:
                                restore = snapshot(restore_row)
                            except ValidationError:
                                code = 'ROLLBACK_TARGET_INVALID'
                            # Only reverse this execution's percentage change.
                            # Same version number alone cannot excuse corrupted
                            # or manually overwritten configuration facts.
                            if restore is not None and (head.percentage != execution.requested_percentage
                                    or restore.percentage != execution.previous_percentage
                                    or any(getattr(head, key) != getattr(restore, key)
                                        for key in ('enabled', 'state', 'shadow_timeout_ms'))):
                                code = 'ROLLBACK_EXECUTION_CONFIG_MISMATCH'
            candidate = None
            if code is None and (head!=proposal.head_snapshot or restore!=proposal.restore_snapshot
                    or head.version!=proposal.head_version or restore.version!=proposal.restore_version):
                code = 'ROLLBACK_PROPOSAL_CONTEXT_CHANGED'
            if code is None:
                candidate = RolloutConfigSnapshot(**{**restore.model_dump(),
                    'version': head.version + 1, 'actor': actor, 'created_at': now.isoformat()})
                values = candidate.model_dump()
                values['enabled'] = int(candidate.enabled)
                session.add(InventoryRolloutConfigModel(**values))
                await session.flush()
            result = InventoryRolloutRollback(rollback_id=uuid4().hex, execution_id=execution_id,
                rollback_status='FAILED' if code else 'SIMULATED_ROLLED_BACK',
                head_version=head.version if head else None,
                restore_version=execution.source_version if execution else None,
                new_version=candidate.version if candidate else None,
                actor=actor, created_at=now, error_code=code)
            values = result.model_dump()
            values['created_at'] = now.isoformat()
            session.add(InventoryRolloutRollbackModel(**values))
            await session.flush()
            if code is None:
                proposal_row.executed_rollback_id = result.rollback_id
            session.add(InventoryRollbackApprovalAuditModel(audit_id=uuid4().hex,proposal_id=proposal_id,
                action='EXECUTION_FAILED' if code else 'EXECUTED',actor=actor,created_at=now.isoformat(),
                error_code=code,rollback_id=result.rollback_id))
            # Config and audit share a single commit, not Repository.update's
            # standalone transaction followed by an independent audit write.
            await session.commit()
            return result

    async def history(self, *, execution_id: str | None = None, limit: int = 100):
        limit = TypeAdapter(Annotated[int, Field(ge=1, le=1000)]).validate_python(limit, strict=True)
        statement = select(InventoryRolloutRollbackModel).order_by(
            InventoryRolloutRollbackModel.created_at.desc(), InventoryRolloutRollbackModel.rollback_id).limit(limit)
        if execution_id is not None:
            statement = statement.where(InventoryRolloutRollbackModel.execution_id == label(execution_id))
        async with self.repository.database.session_factory() as session:
            return tuple(rollback_record(row) for row in (await session.execute(statement)).scalars())
