"""Version/revision-only reconciliation evidence on isolated rollout metadata."""
from datetime import datetime
from typing import Literal

from pydantic import BaseModel,ConfigDict,Field,model_validator
from sqlalchemy import CheckConstraint,ForeignKey,Index,Integer,String,Text
from sqlalchemy.orm import Mapped,mapped_column

from models.inventory_rollout_config import RolloutControlBase


ReconciliationStatus = Literal['ALIGNED','DRIFT','STALE_VERSION','MISSING_RUNTIME',
    'CONFIG_MISSING','CONTENT_MISMATCH','EVIDENCE_MISMATCH']
MismatchType = Literal['CONFIG_MISSING','RUNTIME_MISSING','VERSION','CONTENT',
    'EVIDENCE','CONFIG_SCHEMA','RUNTIME_SCHEMA']
STATUS_SQL = "status IN ('ALIGNED','DRIFT','STALE_VERSION','MISSING_RUNTIME','CONFIG_MISSING','CONTENT_MISMATCH','EVIDENCE_MISMATCH')"


class ReconciliationDetails(BaseModel):
    model_config = ConfigDict(strict=True,extra='forbid',frozen=True)
    environment: str = Field(min_length=1,max_length=64,pattern=r'^[A-Za-z0-9_.-]+$')
    config_version: int | None = Field(default=None,ge=0)
    runtime_version: int | None = Field(default=None,ge=0)
    runtime_revision: int | None = Field(default=None,ge=0)
    apply_version: int | None = Field(default=None,ge=0)
    apply_revision: int | None = Field(default=None,ge=0)
    mismatch_types: tuple[MismatchType,...] = Field(default=(),max_length=7)


class ReconciliationResult(BaseModel):
    model_config = ConfigDict(strict=True,extra='forbid',frozen=True)
    reconciliation_id: str = Field(pattern=r'^[a-f0-9]{64}$')
    environment: str = Field(min_length=1,max_length=64,pattern=r'^[A-Za-z0-9_.-]+$')
    config_version: int | None = Field(default=None,ge=0)
    runtime_version: int | None = Field(default=None,ge=0)
    runtime_revision: int | None = Field(default=None,ge=0)
    status: ReconciliationStatus
    reason_code: str = Field(min_length=1,max_length=64,pattern=r'^[A-Z0-9_]+$')
    details_snapshot: ReconciliationDetails
    created_at: datetime

    @model_validator(mode='after')
    def evidence_consistent(self):
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError('RECONCILIATION_AWARE_TIME_REQUIRED')
        if any(getattr(self,key)!=getattr(self.details_snapshot,key)
                for key in ('environment','config_version','runtime_version','runtime_revision')):
            raise ValueError('RECONCILIATION_DETAILS_BINDING_INVALID')
        if self.status=='ALIGNED':
            if (self.config_version is None or self.runtime_version!=self.config_version
                    or self.runtime_revision is None or self.runtime_revision<1
                    or self.details_snapshot.apply_version!=self.runtime_version
                    or self.details_snapshot.apply_revision!=self.runtime_revision
                    or self.details_snapshot.mismatch_types):
                raise ValueError('RECONCILIATION_ALIGNED_EVIDENCE_INVALID')
        elif not self.details_snapshot.mismatch_types:
            raise ValueError('RECONCILIATION_MISMATCH_TYPE_REQUIRED')
        return self


class ReconciliationAudit(BaseModel):
    model_config = ConfigDict(strict=True,extra='forbid',frozen=True)
    audit_id: str = Field(pattern=r'^[a-f0-9]{64}$')
    environment: str = Field(min_length=1,max_length=64)
    status: ReconciliationStatus
    reason_code: str = Field(min_length=1,max_length=64,pattern=r'^[A-Z0-9_]+$')
    created_at: datetime


class InventoryRuntimeReconciliationModel(RolloutControlBase):
    __tablename__ = 'inventory_runtime_reconciliation'
    __table_args__ = (
        CheckConstraint(STATUS_SQL),
        CheckConstraint('config_version IS NULL OR config_version>=0'),
        CheckConstraint('runtime_version IS NULL OR runtime_version>=0'),
        CheckConstraint('runtime_revision IS NULL OR runtime_revision>=0'),
        Index('ix_runtime_reconciliation_environment_time','environment','created_at'),
    )
    reconciliation_id: Mapped[str] = mapped_column(String(64),primary_key=True)
    environment: Mapped[str] = mapped_column(String(64),nullable=False)
    config_version: Mapped[int | None] = mapped_column(Integer,nullable=True)
    runtime_version: Mapped[int | None] = mapped_column(Integer,nullable=True)
    runtime_revision: Mapped[int | None] = mapped_column(Integer,nullable=True)
    status: Mapped[str] = mapped_column(String(32),nullable=False)
    reason_code: Mapped[str] = mapped_column(String(64),nullable=False)
    details_snapshot: Mapped[str] = mapped_column(Text,nullable=False)
    created_at: Mapped[str] = mapped_column(String(40),nullable=False)


class InventoryRuntimeReconciliationAuditModel(RolloutControlBase):
    __tablename__ = 'inventory_runtime_reconciliation_audit'
    __table_args__ = (CheckConstraint(STATUS_SQL),Index('ix_runtime_reconciliation_audit_env_time','environment','created_at'))
    # One deterministic audit per observation; FK also prevents orphan audit.
    audit_id: Mapped[str] = mapped_column(ForeignKey('inventory_runtime_reconciliation.reconciliation_id',ondelete='RESTRICT'),primary_key=True)
    environment: Mapped[str] = mapped_column(String(64),nullable=False)
    status: Mapped[str] = mapped_column(String(32),nullable=False)
    reason_code: Mapped[str] = mapped_column(String(64),nullable=False)
    created_at: Mapped[str] = mapped_column(String(40),nullable=False)
