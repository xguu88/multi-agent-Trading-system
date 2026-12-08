"""Product repository with database-first and mock-catalog fallback behavior."""

from __future__ import annotations

from collections.abc import Iterable

import structlog

from models.database_models import ProductModel
from models.schemas import Product
from services.database import DatabaseService

logger = structlog.get_logger()


class ProductRepository:#仓库模式
    def __init__(
        self,
        database_service: DatabaseService,
        fallback_products: Iterable[Product],
    ) -> None:
        self.database_service = database_service#数据库服务对象，负责真正执行 SQL 查询
        self.fallback_products = list(fallback_products)#当数据库查询报错、数据库为空的时候，就返回这一批商品，**防止推荐接口返回空列表导致前端报错**。

    async def get_products(self) -> list[Product]:
        try:
            rows = await self.database_service.get_all_products()
            if rows:
                return [self._to_product(row) for row in rows]
            logger.warning("product_repository.database_empty")
        except Exception as exc:
            logger.warning("product_repository.database_failed", error_type=type(exc).__name__)
        return list(self.fallback_products)

    @staticmethod
    def _to_product(row: ProductModel) -> Product:
        return Product(
            product_id=row.product_id,
            name=row.name,
            category=row.category,
            price=row.price,
            description=row.description,
            brand=row.brand,
            seller_id=row.seller_id,
            stock=row.inventory.stock if row.inventory is not None else 0,
            tags=list(row.tags or []),
            image_url=row.image_url,
        )
