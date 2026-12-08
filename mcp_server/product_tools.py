"""Product MCP tool implementations backed by ProductRepository."""

from __future__ import annotations

from services.database import DatabaseService
from services.product_repository import ProductRepository


_vector_service = None
_vector_warmup = None


async def semantic_search_products(query: str, top_k: int = 10, service=None) -> dict:
    global _vector_service, _vector_warmup
    try:
        if service is None:
            if _vector_service is None:
                from services.product_vector_service import ProductVectorService#chroma向量数据库查找
                _vector_service = ProductVectorService()
            if _vector_warmup is None:
                import asyncio
                # Import/model cold start must not occupy a serialized MCP call
                # for tens of seconds. Structured recall serves while warming.
                _vector_warmup = asyncio.create_task(_vector_service.semantic_search("商品", 1))
            if _vector_warmup is not None:
                if not _vector_warmup.done():
                    return {"hits": [], "degraded": True, "reason": "warming_up"}
                try:
                    _vector_warmup.result()
                except Exception:
                    _vector_warmup = None
                    raise
            service = _vector_service
        return await service.semantic_search(query, top_k)
    except Exception as exc:
        import structlog
        structlog.get_logger().warning("semantic_search.failed", error=type(exc).__name__)
        return {"hits": [], "degraded": True, "error_type": type(exc).__name__}


async def search_products(
    category: str | None = None,
    max_price: float | None = None,
    repository: ProductRepository | None = None,
) -> list[dict]:
    """Search products through the repository and return Product-schema data."""
    owns_repository = repository is None
    if repository is None:
        database_service = DatabaseService()
        repository = ProductRepository(
            database_service=database_service,
            fallback_products=[],
        )
    else:
        database_service = None

    try:
        products = await repository.get_products()
        if category is not None:
            products = [product for product in products if product.category == category]
        if max_price is not None:
            products = [product for product in products if product.price <= max_price]
        return [product.model_dump(mode="json") for product in products]
    finally:
        if owns_repository and database_service is not None:
            await database_service.close()
