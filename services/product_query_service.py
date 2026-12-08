"""Agent-facing product query adapter with MCP and repository fallback."""

from __future__ import annotations

from typing import Any

import structlog
from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError
from models.tool_schemas import SemanticResponse

from config import get_settings
from models.schemas import Product
from services.mcp_client import MCPClient, get_shared_mcp_client
from services.product_repository import ProductRepository

logger = structlog.get_logger()


class ProductQueryService:
    def __init__(
        self,
        product_repository: ProductRepository,
        mcp_client: MCPClient | None = None,
        mcp_enabled: bool | None = None,
    ) -> None:
        settings = get_settings()
        self.mcp_enabled = settings.mcp_enabled if mcp_enabled is None else mcp_enabled
        self.mcp_client = mcp_client or get_shared_mcp_client()
        self.product_repository = product_repository

    async def search_products(
        self,
        category: str | None = None,
        max_price: float | None = None,
    ) -> list[Product]:
        if self.mcp_enabled:
            response = await self.mcp_client.call_tool(
                "search_products",
                {"category": category, "max_price": max_price},
            )
            try:
                products = self._extract_products(response)#优先调用mcp服务外部搜索商品
            except ValidationError as exc:
                logger.warning("product_query.invalid_products", error_code="MCP_SCHEMA_ERROR",
                               fields=[str(e["loc"]) for e in exc.errors(include_input=False)])
                products = None
            if products is not None:
                return products

        try:
            products = await self.product_repository.get_products()#本地数据库兜底
            if category is not None:
                products = [product for product in products if product.category == category]
            if max_price is not None:
                products = [product for product in products if product.price <= max_price]
            return products
        except (SQLAlchemyError, ConnectionError, TimeoutError) as exc:
            logger.warning("product_query.repository_failed", error_type=type(exc).__name__)
            return []

    @staticmethod
    def _extract_products(response: Any) -> list[Product] | None:
        payload = response
        if isinstance(response, dict):
            payload = response.get("result", response.get("products"))
        if not isinstance(payload, list):
            return None

        from pydantic import TypeAdapter
        # Reject the batch with indexed diagnostics rather than silently losing items.
        return TypeAdapter(list[Product]).validate_python(payload)

    async def semantic_search_products(self, query: str, top_k: int = 10) -> dict:
        """Semantic retrieval is always MCP-backed; errors retain structured recall."""#RAG搜索
        if not self.mcp_enabled or not get_settings().rag_enabled or not query.strip():
            return {}
        try:
            result = await self.mcp_client.call_tool(
                "semantic_search_products", {"query": query, "top_k": top_k})
            return SemanticResponse.model_validate(result).model_dump() if result is not None else {}
        except (ValidationError, ConnectionError, TimeoutError) as exc:
            logger.warning("product_query.semantic_failed", error=type(exc).__name__)
            return {}
