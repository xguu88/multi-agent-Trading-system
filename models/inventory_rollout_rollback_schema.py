"""Rollback receipts on isolated metadata, never a live rollout command."""
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import CheckConstraint, ForeignKey, Index, Integer, String, text
from sqlalchemy.orm import Mapped, mapped_column

from models.inventory_rollout_config import RolloutControlBase


class InventoryRolloutRollback(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    rollback_id: str = Field(min_length=1, max_length=64, pattern=r'^[A-Za-z0-9_.-]+$')
    execution_id: str = Field(min_length=1, max_length=64, pattern=r'^[A-Za-z0-9_.-]+$')
    rollback_status: Literal['SIMULATED_ROLLED_BACK', 'FAILED']
    head_version: int | None = Field(default=None, ge=0)
    restore_version: int | None = Field(default=None, ge=0)
    new_version: int | None = Field(default=None, ge=0)
    actor: str = Field(min_length=1, max_length=64, pattern=r'^[A-Za-z0-9_.-]+$')
    created_at: datetime
    error_code: str | None = None

    @model_validator(mode='after')
    def validate_receipt(self):
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError('ROLLBACK_AWARE_TIME_REQUIRED')
        if self.rollback_status == 'SIMULATED_ROLLED_BACK':
            if (self.head_version is None or self.restore_version is None
                    or self.restore_version >= self.head_version
                    or self.new_version != self.head_version + 1 or self.error_code is not None):
                raise ValueError('ROLLBACK_SUCCESS_FIELDS_INVALID')
        elif self.new_version is not None or self.error_code is None:
            raise ValueError('ROLLBACK_FAILURE_FIELDS_INVALID')
        return self


class InventoryRolloutRollbackModel(RolloutControlBase):
    __tablename__ = 'inventory_rollout_rollback'
    __table_args__ = (
        CheckConstraint("rollback_status IN ('SIMULATED_ROLLED_BACK','FAILED')"),
        CheckConstraint('head_version IS NULL OR head_version >= 0'),
        CheckConstraint('restore_version IS NULL OR restore_version >= 0'),
        CheckConstraint("(rollback_status='SIMULATED_ROLLED_BACK' AND head_version IS NOT NULL AND restore_version IS NOT NULL AND restore_version<head_version AND new_version IS NOT NULL AND new_version=head_version+1 AND error_code IS NULL) OR (rollback_status='FAILED' AND new_version IS NULL AND error_code IS NOT NULL)"),
        Index('uq_rollout_rollback_applied_execution', 'execution_id', unique=True,
            sqlite_where=text("rollback_status='SIMULATED_ROLLED_BACK'")),
        Index('ix_rollout_rollback_execution_time', 'execution_id', 'created_at'),
    )
    rollback_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    # Unknown execution and missing restore target must also be auditable.
    execution_id: Mapped[str] = mapped_column(String(64), nullable=False)
    rollback_status: Mapped[str] = mapped_column(String(32), nullable=False)
    head_version: Mapped[int | None] = mapped_column(ForeignKey('inventory_rollout_config.version', ondelete='RESTRICT'), nullable=True)
    restore_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    new_version: Mapped[int | None] = mapped_column(ForeignKey('inventory_rollout_config.version', ondelete='RESTRICT'), nullable=True)
    actor: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[str] = mapped_column(String(40), nullable=False)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
