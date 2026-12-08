"""Execution receipts for isolated configuration simulation, never live rollout."""
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import CheckConstraint, ForeignKey, Index, Integer, String, text
from sqlalchemy.orm import Mapped, mapped_column

from models.inventory_rollout_config import RolloutControlBase


class InventoryRolloutExecution(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    execution_id: str = Field(min_length=1,max_length=64,pattern=r'^[A-Za-z0-9_.-]+$')
    approval_id: str = Field(min_length=1,max_length=64,pattern=r'^[A-Za-z0-9_.-]+$')
    execution_status: Literal['SIMULATED_APPLIED','FAILED']
    source_version: int | None = Field(default=None,ge=0)
    target_version: int | None = Field(default=None,ge=0)
    previous_percentage: int | None = Field(default=None,ge=0,le=100)
    requested_percentage: int = Field(ge=0,le=100)
    actor: str = Field(min_length=1,max_length=64,pattern=r'^[A-Za-z0-9_.-]+$')
    created_at: datetime
    error_code: str | None = None

    @model_validator(mode='after')
    def receipt_consistent(self):
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError('EXECUTION_AWARE_TIME_REQUIRED')
        if self.execution_status == 'SIMULATED_APPLIED':
            if (self.source_version is None or self.target_version != self.source_version+1
                    or self.previous_percentage is None or self.error_code is not None):
                raise ValueError('EXECUTION_SUCCESS_FIELDS_INVALID')
        elif self.target_version is not None or self.error_code is None:
            raise ValueError('EXECUTION_FAILURE_FIELDS_INVALID')
        return self


class InventoryRolloutExecutionModel(RolloutControlBase):
    __tablename__ = 'inventory_rollout_execution'
    __table_args__ = (
        CheckConstraint("execution_status IN ('SIMULATED_APPLIED','FAILED')"),
        CheckConstraint('requested_percentage BETWEEN 0 AND 100'),
        CheckConstraint('previous_percentage IS NULL OR previous_percentage BETWEEN 0 AND 100'),
        CheckConstraint('source_version IS NULL OR source_version >= 0'),
        CheckConstraint("(execution_status='SIMULATED_APPLIED' AND source_version IS NOT NULL AND target_version IS NOT NULL AND target_version=source_version+1 AND previous_percentage IS NOT NULL AND error_code IS NULL) OR (execution_status='FAILED' AND target_version IS NULL AND error_code IS NOT NULL)"),
        Index('uq_rollout_execution_applied_approval','approval_id',unique=True,
            sqlite_where=text("execution_status='SIMULATED_APPLIED'")),
        Index('ix_rollout_execution_approval_time','approval_id','created_at'),
    )
    execution_id: Mapped[str] = mapped_column(String(64),primary_key=True)
    # Failed attempts may reference an absent approval; deliberately no FK here.
    approval_id: Mapped[str] = mapped_column(String(64),nullable=False)
    execution_status: Mapped[str] = mapped_column(String(32),nullable=False)
    source_version: Mapped[int | None] = mapped_column(ForeignKey('inventory_rollout_config.version',ondelete='RESTRICT'),nullable=True)
    target_version: Mapped[int | None] = mapped_column(ForeignKey('inventory_rollout_config.version',ondelete='RESTRICT'),nullable=True)
    previous_percentage: Mapped[int | None] = mapped_column(Integer,nullable=True)
    requested_percentage: Mapped[int] = mapped_column(Integer,nullable=False)
    actor: Mapped[str] = mapped_column(String(64),nullable=False)
    created_at: Mapped[str] = mapped_column(String(40),nullable=False)
    error_code: Mapped[str | None] = mapped_column(String(64),nullable=True)
