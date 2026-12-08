"""Isolated rollback proposals and append-only review audit. No authentication."""
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import CheckConstraint, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from models.inventory_rollout_config import RolloutConfigSnapshot, RolloutControlBase
from models.inventory_rollout_execution_schema import InventoryRolloutExecutionModel  # registers isolated FK target
from models.inventory_rollout_rollback_schema import InventoryRolloutRollbackModel  # registers isolated FK target


class RollbackProposalError(ValueError):
    """Stable codes, no raw user/config/SQL values."""


class InventoryRollbackProposal(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    proposal_id: str = Field(min_length=1,max_length=64,pattern=r'^[A-Za-z0-9_.-]+$')
    execution_id: str = Field(min_length=1,max_length=64,pattern=r'^[A-Za-z0-9_.-]+$')
    head_version: int = Field(ge=0)
    restore_version: int = Field(ge=0)
    approval_status: Literal['PENDING_REVIEW','APPROVED','REJECTED','EXPIRED']
    requested_by: str = Field(min_length=1,max_length=64,pattern=r'^[A-Za-z0-9_.-]+$')
    reviewer: str | None = Field(default=None,min_length=1,max_length=64,pattern=r'^[A-Za-z0-9_.-]+$')
    created_at: datetime
    expires_at: datetime
    reviewed_at: datetime | None = None
    error_code: str | None = None
    executed_rollback_id: str | None = Field(default=None,min_length=1,max_length=64)
    head_snapshot: RolloutConfigSnapshot
    restore_snapshot: RolloutConfigSnapshot

    @model_validator(mode='after')
    def consistent_fields(self):
        for stamp in (self.created_at,self.expires_at,self.reviewed_at):
            if stamp is not None and (stamp.tzinfo is None or stamp.utcoffset() is None):
                raise ValueError('ROLLBACK_PROPOSAL_AWARE_TIME_REQUIRED')
        if self.expires_at<=self.created_at or self.restore_version>=self.head_version:
            raise ValueError('ROLLBACK_PROPOSAL_RANGE_INVALID')
        if self.head_snapshot.version!=self.head_version or self.restore_snapshot.version!=self.restore_version:
            raise ValueError('ROLLBACK_PROPOSAL_SNAPSHOT_BINDING_INVALID')
        if self.approval_status in ('APPROVED','REJECTED') and (self.reviewer is None or self.reviewed_at is None):
            raise ValueError('ROLLBACK_PROPOSAL_REVIEWER_REQUIRED')
        if self.executed_rollback_id is not None and self.approval_status!='APPROVED':
            raise ValueError('ROLLBACK_PROPOSAL_CONSUMPTION_INVALID')
        if (self.approval_status=='EXPIRED')!=(self.error_code is not None):
            raise ValueError('ROLLBACK_PROPOSAL_EXPIRY_CODE_INVALID')
        return self


class InventoryRollbackProposalModel(RolloutControlBase):
    __tablename__ = 'inventory_rollout_rollback_proposal'
    __table_args__ = (
        CheckConstraint('restore_version >= 0 AND head_version > restore_version'),
        CheckConstraint("approval_status IN ('PENDING_REVIEW','APPROVED','REJECTED','EXPIRED')"),
        CheckConstraint("approval_status NOT IN ('APPROVED','REJECTED') OR (reviewer IS NOT NULL AND reviewed_at IS NOT NULL)"),
        CheckConstraint("executed_rollback_id IS NULL OR approval_status='APPROVED'"),
        CheckConstraint("(approval_status='EXPIRED' AND error_code IS NOT NULL) OR (approval_status!='EXPIRED' AND error_code IS NULL)"),
        Index('ix_rollback_proposal_execution_status','execution_id','approval_status'),
    )
    proposal_id: Mapped[str] = mapped_column(String(64),primary_key=True)
    execution_id: Mapped[str] = mapped_column(ForeignKey('inventory_rollout_execution.execution_id',ondelete='RESTRICT'),nullable=False)
    head_version: Mapped[int] = mapped_column(ForeignKey('inventory_rollout_config.version',ondelete='RESTRICT'),nullable=False)
    restore_version: Mapped[int] = mapped_column(ForeignKey('inventory_rollout_config.version',ondelete='RESTRICT'),nullable=False)
    approval_status: Mapped[str] = mapped_column(String(32),nullable=False)
    requested_by: Mapped[str] = mapped_column(String(64),nullable=False)
    reviewer: Mapped[str | None] = mapped_column(String(64),nullable=True)
    created_at: Mapped[str] = mapped_column(String(40),nullable=False)
    expires_at: Mapped[str] = mapped_column(String(40),nullable=False)
    reviewed_at: Mapped[str | None] = mapped_column(String(40),nullable=True)
    error_code: Mapped[str | None] = mapped_column(String(64),nullable=True)
    executed_rollback_id: Mapped[str | None] = mapped_column(ForeignKey('inventory_rollout_rollback.rollback_id',ondelete='RESTRICT'),nullable=True,unique=True)
    head_snapshot: Mapped[str] = mapped_column(Text,nullable=False)
    restore_snapshot: Mapped[str] = mapped_column(Text,nullable=False)


class InventoryRollbackApprovalAudit(BaseModel):
    model_config = ConfigDict(strict=True,extra='forbid',frozen=True)
    audit_id: str
    proposal_id: str
    action: Literal['PROPOSED','APPROVED','REJECTED','EXPIRED','EXECUTED','EXECUTION_FAILED']
    actor: str
    created_at: datetime
    error_code: str | None = None
    rollback_id: str | None = None


class InventoryRollbackApprovalAuditModel(RolloutControlBase):
    __tablename__ = 'inventory_rollout_rollback_approval_audit'
    __table_args__ = (CheckConstraint("action IN ('PROPOSED','APPROVED','REJECTED','EXPIRED','EXECUTED','EXECUTION_FAILED')"),)
    audit_id: Mapped[str] = mapped_column(String(64),primary_key=True)
    proposal_id: Mapped[str] = mapped_column(ForeignKey('inventory_rollout_rollback_proposal.proposal_id',ondelete='RESTRICT'),nullable=False,index=True)
    action: Mapped[str] = mapped_column(String(32),nullable=False)
    actor: Mapped[str] = mapped_column(String(64),nullable=False)
    created_at: Mapped[str] = mapped_column(String(40),nullable=False)
    error_code: Mapped[str | None] = mapped_column(String(64),nullable=True)
    rollback_id: Mapped[str | None] = mapped_column(ForeignKey('inventory_rollout_rollback.rollback_id',ondelete='RESTRICT'),nullable=True)


def proposal_record(row):
    values = {key:getattr(row,key) for key in InventoryRollbackProposal.model_fields}
    for key in ('created_at','expires_at','reviewed_at'):
        values[key] = datetime.fromisoformat(values[key]) if values[key] is not None else None
    for key in ('head_snapshot','restore_snapshot'):
        values[key] = RolloutConfigSnapshot.model_validate_json(values[key])
    return InventoryRollbackProposal(**values)
