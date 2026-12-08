"""Asynchronous SQLAlchemy database access service."""

from __future__ import annotations

from collections.abc import Iterable

from sqlalchemy import event, inspect, literal, select, table, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from config import get_settings
from models.database_models import Base, InventoryModel, ProductModel
from models.order_models import OrderModel  # noqa: F401 - registers orders metadata
from models.inventory_outbox import InventoryOutboxModel  # noqa: F401 - registers optional metadata
from models.schemas import Product


class DemoSeedSafetyError(ValueError):
    """Stable code only: no connection URL or business row content."""


class DatabaseService:
    """Own database connections and product/inventory queries."""

    def __init__(
        self,
        database_url: str | None = None,#数据库链接地址
        engine: AsyncEngine | None = None,#外部传入已经建好的数据库
    ) -> None:
        url = database_url or get_settings().database_url
        self.engine = engine or create_async_engine(url, pool_pre_ping=True)#传入外部或者自己创建引擎
        if self.engine.dialect.name == "sqlite":
            # Per DBAPI connection, before any transaction. FK declarations alone
            # do not enforce referential integrity in SQLite.
            @event.listens_for(self.engine.sync_engine, "connect")
            def enable_foreign_keys(connection, record):
                cursor = connection.cursor()
                try:
                    cursor.execute("PRAGMA foreign_keys=ON")
                finally:
                    cursor.close()
        self.session_factory = async_sessionmaker(#创建会话工厂
            self.engine,
            class_=AsyncSession,
            expire_on_commit=False,
        )

    async def create_tables(self, *, include_order_idempotency: bool = True,
                            include_inventory_outbox: bool = False) -> None:
        """Create missing tables, not migrate existing table definitions.

        The operational schema CLI excludes the dedicated I-08 migration. The
        default retains the complete-metadata helper used by isolated fixtures.
        """
        tables = [t for t in Base.metadata.sorted_tables
                  if (include_order_idempotency or t.name != "order_idempotency")
                  and (include_inventory_outbox or t.name != "inventory_outbox")]
        async with self.engine.begin() as connection:
            await connection.run_sync(lambda c: Base.metadata.create_all(c, tables=tables))

    async def get_all_products(self) -> list[ProductModel]:
        async with self.session_factory() as session:
            result = await session.execute(select(ProductModel).order_by(ProductModel.id))
            return list(result.scalars().all())

    async def get_product(self, product_id: str) -> ProductModel | None:
        async with self.session_factory() as session:
            result = await session.execute(
                select(ProductModel).where(ProductModel.product_id == product_id)
            )
            return result.scalar_one_or_none()

    async def get_inventory(self, product_id: str) -> InventoryModel | None:
        async with self.session_factory() as session:
            result = await session.execute(
                select(InventoryModel).where(InventoryModel.product_id == product_id)
            )
            return result.scalar_one_or_none()

    async def get_all_inventory(self) -> list[InventoryModel]:
        async with self.session_factory() as session:
            result = await session.execute(
                select(InventoryModel).order_by(InventoryModel.id)
            )
            return list(result.scalars().all())

    async def seed_products(self, products: Iterable[Product], *,
                            allow_demo_seed: bool = False) -> tuple[int, int]:
        """Explicit, SQLite-only, empty-database demo inserts. Never upsert.

        Authorization is an operator assertion, not proof of deployment isolation.
        Inspect actual tables while holding the SQLite writer lock, so a concurrent
        writer cannot race the emptiness check. Any populated table blocks seed.
        """
        if allow_demo_seed is not True:
            raise DemoSeedSafetyError("DEMO_SEED_AUTHORIZATION_REQUIRED")
        if self.engine.dialect.name != "sqlite":
            raise DemoSeedSafetyError("DEMO_SEED_SQLITE_ONLY")
        items = [Product.model_validate(p.model_dump() if isinstance(p, Product) else p)
                 for p in products]
        if len({p.product_id for p in items}) != len(items):
            raise DemoSeedSafetyError("DEMO_SEED_DUPLICATE_PRODUCT")
        async with self.session_factory() as session:
            await session.execute(text("BEGIN IMMEDIATE"))
            connection = await session.connection()
            names = await connection.run_sync(lambda c: inspect(c).get_table_names())
            for name in names:
                # SQLAlchemy quotes catalog-derived identifiers; no client SQL.
                if await session.scalar(select(literal(1)).select_from(table(name)).limit(1)):
                    raise DemoSeedSafetyError("DEMO_SEED_DATABASE_NOT_EMPTY")
            for product in items:
                session.add(ProductModel(product_id=product.product_id, name=product.name,
                    category=product.category, price=product.price, description=product.description,
                    brand=product.brand, seller_id=product.seller_id, tags=list(product.tags),
                    image_url=product.image_url))
                session.add(InventoryModel(product_id=product.product_id, stock=product.stock))
            await session.commit()
            return len(items), len(items)

    async def close(self) -> None:
        await self.engine.dispose()
