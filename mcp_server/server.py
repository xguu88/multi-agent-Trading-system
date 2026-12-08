"""stdio MCP Server exposing e-commerce business services as tools."""

from __future__ import annotations

import os
import sys
from typing import Annotated
from pydantic import Field, StrictStr

PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from mcp.server import MCPServer

from mcp_server.inventory_tools import (
    get_inventory_batch_stock,
    get_inventory_stock,
)
from mcp_server.order_tools import place_order, get_order_status
from mcp_server.product_tools import search_products, semantic_search_products
from models.schemas import Product
from models.tool_schemas import (ProductID, StockResponse, BatchStockResponse,
                                 SemanticResponse, PlaceOrderResponse, HealthResponse)
from models.tool_schemas import IdempotencyKey, OrderStatusResponse

mcp = MCPServer(
    name="multi-agent-ecommerce-tools",
    description="Service-backed product and inventory tools for the e-commerce agents.",
)


@mcp.tool(name="health_check", structured_output=True)
async def health_check() -> HealthResponse:
    return HealthResponse(status="ok")


@mcp.tool(name="get_inventory_stock", structured_output=True)
async def get_inventory_stock_tool(product_id: ProductID) -> StockResponse:
    return StockResponse.model_validate(await get_inventory_stock(product_id))


@mcp.tool(name="get_inventory_batch_stock", structured_output=True)
async def get_inventory_batch_stock_tool(
    product_ids: Annotated[list[ProductID], Field(max_length=100)],
) -> BatchStockResponse:
    return BatchStockResponse.model_validate(await get_inventory_batch_stock(product_ids))


@mcp.tool(name="search_products", structured_output=True)
async def search_products_tool(
    category: str | None = None,
    max_price: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = None,
) -> list[Product]:
    return [Product.model_validate(p) for p in await search_products(category=category, max_price=max_price)]


@mcp.tool(name="semantic_search_products", structured_output=True)
async def semantic_search_products_tool(
    query: Annotated[StrictStr, Field(min_length=1)],
    top_k: Annotated[int, Field(gt=0, le=100)] = 10,
) -> SemanticResponse:
    return SemanticResponse.model_validate(await semantic_search_products(query, top_k))


@mcp.tool(name="place_order", structured_output=True)
async def place_order_tool(
    user_id: ProductID,
    product_id: ProductID,
    quantity: Annotated[int, Field(strict=True, gt=0)],
    idempotency_key: IdempotencyKey,
) -> PlaceOrderResponse:
    return PlaceOrderResponse.model_validate(await place_order(
        user_id=user_id,
        product_id=product_id,
        quantity=quantity,
        idempotency_key=idempotency_key,
    ))


@mcp.tool(name="get_order_status", structured_output=True)
async def get_order_status_tool(user_id: ProductID, idempotency_key: IdempotencyKey) -> OrderStatusResponse:
    return OrderStatusResponse.model_validate(await get_order_status(user_id, idempotency_key))


if __name__ == "__main__":
    mcp.run(transport="stdio")
