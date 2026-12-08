"""Isolated human review records; APPROVED never authorizes traffic changes."""
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import CheckConstraint, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from models.inventory_rollout_config import RolloutControlBase
from models.inventory_rollout_guard_schema import InventoryRolloutGuardResult


class InventoryRolloutApproval(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    approval_id: str = Field(min_length=1, max_length=64, pattern=r'^[A-Za-z0-9_.-]+$')
    rollout_version: int = Field(ge=0)
    guard_decision: Literal['SAFE_TO_INCREASE', 'HOLD', 'ROLLBACK_REQUIRED']
    approval_status: Literal['PENDING_REVIEW', 'APPROVED', 'REJECTED', 'EXPIRED']
    requested_by: str = Field(min_length=1, max_length=64, pattern=r'^[A-Za-z0-9_.-]+$')
    reviewer: str | None = Field(default=None, min_length=1, max_length=64, pattern=r'^[A-Za-z0-9_.-]+$')
    created_at: datetime
    expires_at: datetime
    reviewed_at: datetime | None = None
    expired_reason: Literal['TTL', 'VERSION_REPLACED'] | None = None
    guard_snapshot: InventoryRolloutGuardResult

    @model_validator(mode='after')
    def consistent_record(self):
        for stamp in (self.created_at, self.expires_at, self.reviewed_at):
            if stamp is not None and (stamp.tzinfo is None or stamp.utcoffset() is None):
                raise ValueError('APPROVAL_AWARE_TIME_REQUIRED')
        if self.expires_at <= self.created_at:
            raise ValueError('APPROVAL_EXPIRY_INVALID')
        if self.rollout_version != self.guard_snapshot.version or self.guard_decision != self.guard_snapshot.decision:
            raise ValueError('APPROVAL_GUARD_BINDING_INVALID')
        if self.approval_status in ('APPROVED', 'REJECTED') and (self.reviewer is None or self.reviewed_at is None):
            raise ValueError('APPROVAL_REVIEWER_REQUIRED')
        if self.approval_status == 'APPROVED' and self.guard_decision != 'SAFE_TO_INCREASE':
            raise ValueError('APPROVAL_GUARD_NOT_SAFE')
        if (self.approval_status == 'EXPIRED') != (self.expired_reason is not None):
            raise ValueError('APPROVAL_EXPIRED_REASON_INVALID')
        if self.approval_status == 'PENDING_REVIEW' and (self.reviewer is not None or self.reviewed_at is not None):
            raise ValueError('APPROVAL_PENDING_HAS_REVIEW')
        return self


class InventoryRolloutApprovalModel(RolloutControlBase):
    __tablename__ = 'inventory_rollout_approval'
    __table_args__ = (
        CheckConstraint('rollout_version >= 0'),
        CheckConstraint("guard_decision IN ('SAFE_TO_INCREASE','HOLD','ROLLBACK_REQUIRED')"),
        CheckConstraint("approval_status IN ('PENDING_REVIEW','APPROVED','REJECTED','EXPIRED')"),
        CheckConstraint("approval_status != 'APPROVED' OR guard_decision='SAFE_TO_INCREASE'"),
        CheckConstraint("approval_status NOT IN ('APPROVED','REJECTED') OR (reviewer IS NOT NULL AND reviewed_at IS NOT NULL)"),
        CheckConstraint("(approval_status='EXPIRED' AND expired_reason IN ('TTL','VERSION_REPLACED') AND expired_reason IS NOT NULL) OR (approval_status!='EXPIRED' AND expired_reason IS NULL)"),
        Index('ix_rollout_approval_version_status', 'rollout_version', 'approval_status'),
    )
    approval_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    rollout_version: Mapped[int] = mapped_column(ForeignKey('inventory_rollout_config.version', ondelete='RESTRICT'), nullable=False)
    guard_decision: Mapped[str] = mapped_column(String(32), nullable=False)
    approval_status: Mapped[str] = mapped_column(String(32), nullable=False)
    requested_by: Mapped[str] = mapped_column(String(64), nullable=False)
    reviewer: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[str] = mapped_column(String(40), nullable=False)
    expires_at: Mapped[str] = mapped_column(String(40), nullable=False)
    reviewed_at: Mapped[str | None] = mapped_column(String(40), nullable=True)
    expired_reason: Mapped[str | None] = mapped_column(String(32), nullable=True)
    guard_snapshot: Mapped[str] = mapped_column(Text, nullable=False)
