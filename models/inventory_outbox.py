"""Stage 1 persistent schema only. No producer/consumer business logic."""
from __future__ import annotations

from sqlalchemy import CheckConstraint, ForeignKey, Index, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from models.database_models import Base


class InventoryOutboxModel(Base):
    __tablename__ = "inventory_outbox"
    __table_args__ = (
        UniqueConstraint("product_id", "stock_version", name="uq_outbox_product_version"),
        CheckConstraint("typeof(stock_version) = 'integer' AND stock_version >= 0", name="ck_outbox_version"),
        CheckConstraint("typeof(stock) = 'integer' AND stock >= 0", name="ck_outbox_stock"),
        CheckConstraint("typeof(attempt_count) = 'integer' AND attempt_count >= 0", name="ck_outbox_attempts"),
        CheckConstraint("status IN ('PENDING','LEASED','DELIVERED','DEAD')", name="ck_outbox_status"),
        Index("ix_outbox_due", "status", "next_retry_at", "created_at", "event_id"),
        Index("ix_outbox_lease", "status", "lease_until"),
    )

    event_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    product_id: Mapped[str] = mapped_column(String(64), ForeignKey("inventory.product_id", ondelete="RESTRICT"), nullable=False)
    stock_version: Mapped[int] = mapped_column(Integer, nullable=False)
    stock: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(16), default="PENDING", server_default="PENDING", nullable=False)
    attempt_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    next_retry_at: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[int] = mapped_column(Integer, nullable=False)
    delivered_at: Mapped[int | None] = mapped_column(Integer, nullable=True)
    lease_token: Mapped[str | None] = mapped_column(String(64), nullable=True)
    lease_until: Mapped[int | None] = mapped_column(Integer, nullable=True)
    last_error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
