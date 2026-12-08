"""Isolated Stage 4.1 contract. NOT registered in production Base.metadata.

The production Stage 1 table uses LEASED, not PROCESSING/FAILED. This mapping
must only be installed in a new isolated database until a migration is approved.
"""
from sqlalchemy import Column, Table, CheckConstraint, ForeignKey, Index, Integer, String, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from enum import Enum


class OutboxState(str, Enum):
    PENDING = 'PENDING'
    PROCESSING = 'PROCESSING'
    DELIVERED = 'DELIVERED'
    FAILED = 'FAILED'
    DEAD = 'DEAD'


class IsolatedOutboxBase(DeclarativeBase):
    pass


# Reference metadata only; Repository never runs create_all or creates inventory.
Table('inventory', IsolatedOutboxBase.metadata,
      Column('product_id', String(64), primary_key=True))


class InventoryOutboxEvent(IsolatedOutboxBase):
    __tablename__ = 'inventory_outbox'
    __table_args__ = (
        UniqueConstraint('product_id', 'stock_version', name='uq_stage41_product_version'),
        CheckConstraint("status IN ('PENDING','PROCESSING','DELIVERED','FAILED','DEAD')", name='ck_stage41_status'),
        CheckConstraint("typeof(stock)='integer' AND stock>=0 AND typeof(stock_version)='integer' AND stock_version>=0 AND typeof(attempt_count)='integer' AND attempt_count>=0", name='ck_stage41_numbers'),
        CheckConstraint("(status='PROCESSING' AND lease_token IS NOT NULL AND lease_until IS NOT NULL) OR (status!='PROCESSING' AND lease_token IS NULL AND lease_until IS NULL)", name='ck_stage41_ownership'),
        CheckConstraint("(status='DELIVERED' AND delivered_at IS NOT NULL) OR (status!='DELIVERED' AND delivered_at IS NULL)", name='ck_stage41_delivery'),
        CheckConstraint("status NOT IN ('FAILED','DEAD') OR last_error_code IS NOT NULL", name='ck_stage41_error'),
        Index('ix_stage41_due', 'status', 'next_retry_at', 'created_at', 'event_id'),
        Index('ix_stage41_stuck', 'status', 'lease_until', 'event_id'),
    )
    event_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    product_id: Mapped[str] = mapped_column(String(64), ForeignKey('inventory.product_id', ondelete='RESTRICT'), nullable=False)
    stock_version: Mapped[int] = mapped_column(Integer, nullable=False)
    stock: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default='PENDING', server_default='PENDING')
    attempt_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default='0')
    next_retry_at: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[int] = mapped_column(Integer, nullable=False)
    delivered_at: Mapped[int | None] = mapped_column(Integer)
    lease_token: Mapped[str | None] = mapped_column(String(64))
    lease_until: Mapped[int | None] = mapped_column(Integer)
    last_error_code: Mapped[str | None] = mapped_column(String(64))
