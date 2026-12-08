"""Lifecycle evidence, on isolated rollout metadata only; never production Base."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import CheckConstraint, Float, ForeignKey, Index, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from models.inventory_rollout_config import RolloutControlBase


class InventoryShadowObservation(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True, allow_inf_nan=False)
    observation_id: str = Field(min_length=1, max_length=64, pattern=r'^[A-Za-z0-9_.-]+$')
    version: int = Field(ge=0)
    outcome: Literal['START', 'SUCCESS', 'FAILED', 'TIMEOUT']
    latency_ms: float | None = Field(default=None, ge=0)
    started_at: str
    finished_at: str | None = None

    @model_validator(mode='after')
    def lifecycle_fields(self):
        if self.outcome == 'START':
            if self.latency_ms is not None or self.finished_at is not None:
                raise ValueError('SHADOW_START_HAS_TERMINAL_FIELDS')
        elif self.latency_ms is None or self.finished_at is None:
            raise ValueError('SHADOW_TERMINAL_FIELDS_MISSING')
        return self


class InventoryShadowObservationModel(RolloutControlBase):
    __tablename__ = 'inventory_shadow_observation'
    __table_args__ = (
        CheckConstraint('version >= 0'),
        CheckConstraint("outcome IN ('START','SUCCESS','FAILED','TIMEOUT')"),
        CheckConstraint("(outcome='START' AND latency_ms IS NULL AND finished_at IS NULL) OR "
            "(outcome!='START' AND latency_ms >= 0 AND latency_ms IS NOT NULL AND finished_at IS NOT NULL)"),
        Index('ix_shadow_observation_version_outcome', 'version', 'outcome'),
    )
    observation_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    version: Mapped[int] = mapped_column(ForeignKey('inventory_rollout_config.version', ondelete='RESTRICT'), nullable=False)
    outcome: Mapped[str] = mapped_column(String(16), nullable=False)
    latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    started_at: Mapped[str] = mapped_column(String(40), nullable=False)
    finished_at: Mapped[str | None] = mapped_column(String(40), nullable=True)
