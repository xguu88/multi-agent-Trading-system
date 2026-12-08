"""Independent SQLite runtime SIMULATION, not production deployment evidence."""
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import CheckConstraint, ForeignKey, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from models.inventory_rollout_config import RolloutConfigSnapshot, RolloutControlBase


class InventoryRuntimeSnapshot(BaseModel):
    model_config = ConfigDict(strict=True,extra='forbid',frozen=True)
    environment: str = Field(min_length=1,max_length=64,pattern=r'^[A-Za-z0-9_.-]+$')
    runtime_revision: int = Field(default=0,ge=0)
    applied_version: int | None = Field(default=None,ge=0)
    applied_config: RolloutConfigSnapshot | None = None
    last_apply_id: str | None = None

    @model_validator(mode='after')
    def runtime_evidence(self):
        if self.applied_version is None:
            if self.runtime_revision!=0 or self.applied_config is not None or self.last_apply_id is not None:
                raise ValueError('DEPLOYMENT_UNINITIALIZED_STATE_INVALID')
        elif (self.runtime_revision<1 or self.applied_config is None or self.last_apply_id is None
                or self.applied_config.version!=self.applied_version):
            raise ValueError('DEPLOYMENT_RUNTIME_BINDING_INVALID')
        return self


class DeploymentApply(BaseModel):
    model_config = ConfigDict(strict=True,extra='forbid',frozen=True)
    apply_id: str
    environment: str = Field(min_length=1,max_length=64,pattern=r'^[A-Za-z0-9_.-]+$')
    idempotency_key: str = Field(min_length=1,max_length=64,pattern=r'^[A-Za-z0-9_.-]+$')
    requested_version: int = Field(ge=0)
    expected_runtime_revision: int = Field(ge=0)
    before_revision: int = Field(ge=0)
    after_revision: int = Field(ge=0)
    before_version: int | None = Field(default=None,ge=0)
    after_version: int | None = Field(default=None,ge=0)
    apply_status: Literal['SIMULATED_APPLIED','FAILED']
    actor: str = Field(min_length=1,max_length=64,pattern=r'^[A-Za-z0-9_.-]+$')
    created_at: datetime
    error_code: str | None = None

    @model_validator(mode='after')
    def state_transition(self):
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError('DEPLOYMENT_AWARE_TIME_REQUIRED')
        if self.apply_status=='SIMULATED_APPLIED':
            if (self.after_revision!=self.before_revision+1 or self.before_revision!=self.expected_runtime_revision
                    or self.after_version!=self.requested_version or self.error_code is not None):
                raise ValueError('DEPLOYMENT_SUCCESS_FIELDS_INVALID')
        elif (self.after_revision!=self.before_revision or self.after_version!=self.before_version or self.error_code is None):
            raise ValueError('DEPLOYMENT_FAILURE_CHANGED_RUNTIME')
        return self


class DeploymentAudit(BaseModel):
    model_config = ConfigDict(strict=True,extra='forbid',frozen=True)
    audit_id: str
    apply_id: str
    action: Literal['APPLIED','APPLY_FAILED']
    created_at: datetime
    actor: str
    error_code: str | None = None


class InventoryDeploymentStatus(BaseModel):
    model_config = ConfigDict(strict=True,extra='forbid',frozen=True)
    environment: str
    config_version: int | None = Field(default=None,ge=0)
    runtime: InventoryRuntimeSnapshot
    in_sync: bool
    status: Literal['ALIGNED','UNINITIALIZED','VERSION_MISMATCH','CONTENT_MISMATCH','EVIDENCE_MISMATCH','CONFIG_MISSING']


class DeploymentApplyModel(RolloutControlBase):
    __tablename__ = 'inventory_deployment_apply'
    __table_args__ = (
        UniqueConstraint('environment','idempotency_key'),
        CheckConstraint('requested_version>=0 AND expected_runtime_revision>=0 AND before_revision>=0'),
        CheckConstraint("apply_status IN ('SIMULATED_APPLIED','FAILED')"),
        CheckConstraint("(apply_status='SIMULATED_APPLIED' AND after_revision=before_revision+1 AND before_revision=expected_runtime_revision AND after_version IS NOT NULL AND after_version=requested_version AND error_code IS NULL) OR (apply_status='FAILED' AND after_revision=before_revision AND after_version IS before_version AND error_code IS NOT NULL)"),
        Index('ix_deployment_apply_environment_time','environment','created_at'),
    )
    apply_id: Mapped[str] = mapped_column(String(64),primary_key=True)
    environment: Mapped[str] = mapped_column(String(64),nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(64),nullable=False)
    requested_version: Mapped[int] = mapped_column(Integer,nullable=False)
    expected_runtime_revision: Mapped[int] = mapped_column(Integer,nullable=False)
    before_revision: Mapped[int] = mapped_column(Integer,nullable=False)
    after_revision: Mapped[int] = mapped_column(Integer,nullable=False)
    before_version: Mapped[int | None] = mapped_column(ForeignKey('inventory_rollout_config.version',ondelete='RESTRICT'),nullable=True)
    after_version: Mapped[int | None] = mapped_column(ForeignKey('inventory_rollout_config.version',ondelete='RESTRICT'),nullable=True)
    apply_status: Mapped[str] = mapped_column(String(32),nullable=False)
    actor: Mapped[str] = mapped_column(String(64),nullable=False)
    created_at: Mapped[str] = mapped_column(String(40),nullable=False)
    error_code: Mapped[str | None] = mapped_column(String(64),nullable=True)


class InventoryRuntimeModel(RolloutControlBase):
    __tablename__ = 'inventory_deployment_runtime'
    __table_args__ = (CheckConstraint('runtime_revision>=1 AND applied_version>=0'),)
    environment: Mapped[str] = mapped_column(String(64),primary_key=True)
    runtime_revision: Mapped[int] = mapped_column(Integer,nullable=False)
    applied_version: Mapped[int] = mapped_column(ForeignKey('inventory_rollout_config.version',ondelete='RESTRICT'),nullable=False)
    applied_config: Mapped[str] = mapped_column(Text,nullable=False)
    last_apply_id: Mapped[str] = mapped_column(ForeignKey('inventory_deployment_apply.apply_id',ondelete='RESTRICT'),nullable=False)


class DeploymentAuditModel(RolloutControlBase):
    __tablename__ = 'inventory_deployment_audit'
    __table_args__ = (CheckConstraint("action IN ('APPLIED','APPLY_FAILED')"),)
    audit_id: Mapped[str] = mapped_column(String(64),primary_key=True)
    apply_id: Mapped[str] = mapped_column(ForeignKey('inventory_deployment_apply.apply_id',ondelete='RESTRICT'),nullable=False,unique=True)
    action: Mapped[str] = mapped_column(String(32),nullable=False)
    actor: Mapped[str] = mapped_column(String(64),nullable=False)
    created_at: Mapped[str] = mapped_column(String(40),nullable=False)
    error_code: Mapped[str | None] = mapped_column(String(64),nullable=True)
