"""Manual rollback proposal/review/execute facade. No production API or DDL."""
from datetime import datetime,timedelta,timezone
from typing import Annotated,Callable
from uuid import uuid4

from pydantic import Field,TypeAdapter,ValidationError
from sqlalchemy import select,text

from models.inventory_rollout_config import InventoryRolloutConfigModel
from models.inventory_rollout_execution_schema import InventoryRolloutExecutionModel
from models.inventory_rollout_rollback_approval_schema import (
    InventoryRollbackProposal,InventoryRollbackProposalModel,
    InventoryRollbackApprovalAudit,InventoryRollbackApprovalAuditModel,
    RollbackProposalError,proposal_record,
)
from services.inventory_rollout_approval import label
from services.inventory_rollout_executor import execution_record
from services.inventory_rollout_repository import snapshot
from services.inventory_rollout_rollback import InventoryRolloutRollbackService


async def context(session,execution_id):
    row = await session.get(InventoryRolloutExecutionModel,execution_id)
    if row is None: raise RollbackProposalError('ROLLBACK_EXECUTION_NOT_FOUND')
    try: execution = execution_record(row)
    except ValidationError: raise RollbackProposalError('ROLLBACK_EXECUTION_INVALID') from None
    if execution.execution_status!='SIMULATED_APPLIED':
        raise RollbackProposalError('ROLLBACK_EXECUTION_NOT_APPLIED')
    head_row = (await session.execute(select(InventoryRolloutConfigModel)
        .order_by(InventoryRolloutConfigModel.version.desc()).limit(1))).scalar_one_or_none()
    if head_row is None or head_row.version!=execution.target_version:
        raise RollbackProposalError('ROLLBACK_HEAD_VERSION_MISMATCH')
    restore_row = await session.get(InventoryRolloutConfigModel,execution.source_version)
    if restore_row is None: raise RollbackProposalError('ROLLBACK_TARGET_VERSION_NOT_FOUND')
    try: head,restore = snapshot(head_row),snapshot(restore_row)
    except ValidationError: raise RollbackProposalError('ROLLBACK_CONTEXT_INVALID') from None
    if (head.percentage!=execution.requested_percentage or restore.percentage!=execution.previous_percentage
            or any(getattr(head,k)!=getattr(restore,k) for k in ('enabled','state','shadow_timeout_ms'))):
        raise RollbackProposalError('ROLLBACK_EXECUTION_CONFIG_MISMATCH')
    return head,restore


def add_audit(session,proposal_id,action,actor,now,*,error_code=None,rollback_id=None):
    session.add(InventoryRollbackApprovalAuditModel(audit_id=uuid4().hex,proposal_id=proposal_id,
        action=action,actor=actor,created_at=now.isoformat(),error_code=error_code,rollback_id=rollback_id))


class InventoryRollbackApprovalService:
    def __init__(self,repository,*,ttl_seconds=1800,clock:Callable[[],datetime] | None=None):
        if type(ttl_seconds) is not int or not 60<=ttl_seconds<=86400:
            raise ValueError('ROLLBACK_PROPOSAL_TTL_INVALID')
        self.repository,self.ttl_seconds = repository,ttl_seconds
        self.clock = clock if clock is not None else lambda:datetime.now(timezone.utc)

    def _now(self):
        value = self.clock()
        if not isinstance(value,datetime) or value.tzinfo is None or value.utcoffset() is None:
            raise ValueError('ROLLBACK_PROPOSAL_AWARE_TIME_REQUIRED')
        return value.astimezone(timezone.utc)

    async def propose(self,execution_id,*,requested_by):
        execution_id,actor = label(execution_id),label(requested_by)
        async with self.repository.database.session_factory() as session:
            await session.execute(text('BEGIN IMMEDIATE'))
            head,restore = await context(session,execution_id)
            now = self._now()
            candidate = InventoryRollbackProposal(proposal_id=uuid4().hex,execution_id=execution_id,
                head_version=head.version,restore_version=restore.version,approval_status='PENDING_REVIEW',
                requested_by=actor,created_at=now,expires_at=now+timedelta(seconds=self.ttl_seconds),
                head_snapshot=head,restore_snapshot=restore)
            values = candidate.model_dump(exclude={'head_snapshot','restore_snapshot'})
            values['created_at'],values['expires_at'] = now.isoformat(),candidate.expires_at.isoformat()
            session.add(InventoryRollbackProposalModel(**values,head_snapshot=head.model_dump_json(),restore_snapshot=restore.model_dump_json()))
            await session.flush()
            add_audit(session,candidate.proposal_id,'PROPOSED',actor,now)
            await session.commit()
            return candidate

    async def _validate_live(self,session,row,now,actor):
        proposal = proposal_record(row)
        if row.executed_rollback_id is not None or row.approval_status in ('REJECTED','EXPIRED'):
            return proposal
        code = None
        if now>=proposal.expires_at: code = 'ROLLBACK_PROPOSAL_EXPIRED'
        else:
            try:
                head,restore = await context(session,row.execution_id)
                if head!=proposal.head_snapshot or restore!=proposal.restore_snapshot:
                    code = 'ROLLBACK_PROPOSAL_CONTEXT_CHANGED'
            except RollbackProposalError as exc: code = str(exc)
        if code is not None:
            row.approval_status,row.error_code = 'EXPIRED',code
            add_audit(session,row.proposal_id,'EXPIRED',actor,now,error_code=code)
        return proposal_record(row)

    async def get(self,proposal_id):
        proposal_id = label(proposal_id)
        async with self.repository.database.session_factory() as session:
            await session.execute(text('BEGIN IMMEDIATE'))
            row = await session.get(InventoryRollbackProposalModel,proposal_id)
            if row is None: raise RollbackProposalError('ROLLBACK_PROPOSAL_NOT_FOUND')
            result = await self._validate_live(session,row,self._now(),'system-validation')
            await session.commit()
            return result

    async def review(self,proposal_id,*,approval_status,reviewer):
        proposal_id,actor = label(proposal_id),label(reviewer)
        if approval_status not in ('APPROVED','REJECTED'):
            raise RollbackProposalError('ROLLBACK_REVIEW_STATUS_INVALID')
        async with self.repository.database.session_factory() as session:
            await session.execute(text('BEGIN IMMEDIATE'))
            row = await session.get(InventoryRollbackProposalModel,proposal_id)
            if row is None: raise RollbackProposalError('ROLLBACK_PROPOSAL_NOT_FOUND')
            now = self._now()
            await self._validate_live(session,row,now,actor)
            if row.approval_status=='PENDING_REVIEW':
                row.approval_status,row.reviewer,row.reviewed_at = approval_status,actor,now.isoformat()
                add_audit(session,row.proposal_id,approval_status,actor,now)
            elif row.approval_status!='EXPIRED' and (row.approval_status!=approval_status or row.reviewer!=actor):
                raise RollbackProposalError('ROLLBACK_PROPOSAL_ALREADY_REVIEWED')
            result = proposal_record(row)
            await session.commit()
            return result

    async def execute(self,proposal_id,*,actor):
        proposal = await self.get(proposal_id)
        if proposal.approval_status!='APPROVED':
            raise RollbackProposalError('ROLLBACK_APPROVAL_NOT_APPROVED')
        # Simulator independently checks persistent approval again inside the
        # config+rollback+consumption+audit transaction, closing the get/execute race.
        return await InventoryRolloutRollbackService(self.repository,clock=self.clock).rollback(
            proposal.execution_id,actor=actor,proposal_id=proposal.proposal_id)

    async def audit(self,proposal_id,*,limit=100):
        proposal_id = label(proposal_id)
        limit = TypeAdapter(Annotated[int,Field(ge=1,le=1000)]).validate_python(limit,strict=True)
        async with self.repository.database.session_factory() as session:
            rows = (await session.execute(select(InventoryRollbackApprovalAuditModel)
                .where(InventoryRollbackApprovalAuditModel.proposal_id==proposal_id)
                .order_by(InventoryRollbackApprovalAuditModel.created_at,InventoryRollbackApprovalAuditModel.audit_id).limit(limit))).scalars()
            return tuple(InventoryRollbackApprovalAudit(**{k:datetime.fromisoformat(row.created_at) if k=='created_at'
                else getattr(row,k) for k in InventoryRollbackApprovalAudit.model_fields}) for row in rows)
