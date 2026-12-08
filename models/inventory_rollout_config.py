"""Development-only control contracts and separate, explicitly-created metadata."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import CheckConstraint, ForeignKey, Integer, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from models.inventory_rollout_schemas import InventoryRolloutResult


class RolloutControlBase(DeclarativeBase):
    pass


class RolloutSettings(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    enabled: bool = False
    percentage: int = Field(default=0, ge=0, le=100)
    state: Literal['OFF', 'SHADOW', 'CANARY'] = 'OFF'
    shadow_timeout_ms: int = Field(default=5000, ge=1, le=60_000)

    @model_validator(mode='after')
    def consistent_state(self):
        if self.state == 'OFF' and (self.enabled or self.percentage != 0):
            raise ValueError('ROLLOUT_OFF_MUST_BE_DISABLED')
        if self.state != 'OFF' and not self.enabled:
            raise ValueError('ROLLOUT_ACTIVE_MUST_BE_ENABLED')
        return self


class RolloutConfigSnapshot(RolloutSettings):
    version: int = Field(ge=0)
    actor: str = Field(min_length=1, max_length=64, pattern=r'^[A-Za-z0-9_.-]+$')
    created_at: str


class InventoryRolloutConfigModel(RolloutControlBase):
    # Append-only revisions also form the audit history. Latest version is head.
    __tablename__ = 'inventory_rollout_config'
    __table_args__ = (
        CheckConstraint('version >= 0'),
        CheckConstraint('enabled IN (0,1)'),
        CheckConstraint('percentage BETWEEN 0 AND 100'),
        CheckConstraint("state IN ('OFF','SHADOW','CANARY')"),
        CheckConstraint("(state = 'OFF' AND enabled = 0 AND percentage = 0) OR (state != 'OFF' AND enabled = 1)"),
        CheckConstraint('shadow_timeout_ms BETWEEN 1 AND 60000'),
    )
    version: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    enabled: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    percentage: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    state: Mapped[str] = mapped_column(String(16), nullable=False, default='OFF')
    shadow_timeout_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=5000)
    actor: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[str] = mapped_column(String(40), nullable=False)


class RolloutCounters(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    shadow_total: int = Field(default=0, ge=0)
    match: int = Field(default=0, ge=0)
    mismatch: int = Field(default=0, ge=0)
    timeout: int = Field(default=0, ge=0)
    unknown: int = Field(default=0, ge=0)


class InventoryRolloutMetricModel(RolloutControlBase):
    __tablename__ = 'inventory_rollout_metrics'
    __table_args__ = tuple(CheckConstraint(f'{name} >= 0') for name in RolloutCounters.model_fields)
    observation_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    version: Mapped[int] = mapped_column(ForeignKey('inventory_rollout_config.version', ondelete='RESTRICT'), nullable=False, index=True)
    outcome: Mapped[str] = mapped_column(String(32), nullable=False)
    created_at: Mapped[str] = mapped_column(String(40), nullable=False)
    shadow_total: Mapped[int] = mapped_column(Integer, nullable=False)
    match: Mapped[int] = mapped_column(Integer, nullable=False)
    mismatch: Mapped[int] = mapped_column(Integer, nullable=False)
    timeout: Mapped[int] = mapped_column(Integer, nullable=False)
    unknown: Mapped[int] = mapped_column(Integer, nullable=False)


class InventoryControlPlaneResult(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    report: InventoryRolloutResult
    config_version: int | None = Field(default=None, ge=0)
    configured_state: Literal['OFF', 'SHADOW', 'CANARY'] = 'OFF'
    effective_state: Literal['OFF', 'SHADOW'] = 'OFF'
    metrics_saved: bool = False
    observation_id: str | None = None
    observation_saved: bool = False
    error_codes: tuple[str, ...] = ()
