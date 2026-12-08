"""SQLAlchemy ORM models for products and inventory."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import CheckConstraint, DateTime, Float, ForeignKey, Integer, JSON, String, Text, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class ProductModel(Base):#这是一段 **SQLAlchemy ORM（声明式模型）** 代码，定义数据库里 `products` 表的结构，名字叫 `ProductModel`，对应商品表
    __tablename__ = "products"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    product_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    category: Mapped[str] = mapped_column(String(100), nullable=False)
    price: Mapped[float] = mapped_column(Float, nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    brand: Mapped[str] = mapped_column(String(100), default="", nullable=False)
    seller_id: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    tags: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    image_url: Mapped[str] = mapped_column(String(1024), default="", nullable=False)

    inventory: Mapped[InventoryModel | None] = relationship(
        back_populates="product",
        cascade="all, delete-orphan",
        uselist=False,
        lazy="selectin",
    )


class InventoryModel(Base):
    __tablename__ = "inventory"
    __table_args__ = (CheckConstraint("typeof(version) = 'integer' AND version >= 0", name="ck_inventory_version"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    product_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("products.product_id", ondelete="CASCADE"),
        unique=True,
        index=True,
        nullable=False,
    )
    stock: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    # Stage 1 only: no runtime increment or publication changes.
    version: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    updated_time: Mapped[datetime] = mapped_column(
        DateTime,
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    product: Mapped[ProductModel] = relationship(back_populates="inventory")
