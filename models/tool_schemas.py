"""Explicit wire contracts; numeric coercion is retained except for identifiers/stock."""
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StrictStr, TypeAdapter, model_validator

from models.schemas import Product

ProductID = Annotated[StrictStr, Field(min_length=1, max_length=64)]
IdempotencyKey = Annotated[StrictStr, Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9._:-]+$")]
Stock = Annotated[int, Field(strict=True, ge=0)]


class StockRequest(BaseModel):
    product_id: ProductID


class BatchStockRequest(BaseModel):
    product_ids: list[ProductID] = Field(max_length=100)


class StockResponse(BaseModel):
    product_id: ProductID
    stock: Stock | None
    source: Literal["redis", "database", "unknown", "mcp_unspecified"] = "mcp_unspecified"


class BatchStockResponse(BaseModel):
    stocks: dict[ProductID, Stock | None]
    sources: dict[ProductID, Literal["redis", "database", "unknown", "mcp_unspecified"]] = Field(default_factory=dict)


class SearchRequest(BaseModel):
    category: str | None = None
    max_price: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class SemanticRequest(BaseModel):
    query: StrictStr = Field(min_length=1)
    top_k: int = Field(default=10, gt=0, le=100)


class SemanticHit(BaseModel):
    product_id: ProductID
    similarity: float = Field(ge=-1, le=1, allow_inf_nan=False)
    metadata: dict = Field(default_factory=dict)


class SemanticResponse(BaseModel):
    hits: list[SemanticHit]
    degraded: bool = False
    reason: str | None = None
    error_type: str | None = None


class PlaceOrderRequest(BaseModel):
    user_id: ProductID
    product_id: ProductID
    quantity: int = Field(strict=True, gt=0)
    idempotency_key: IdempotencyKey


class PlaceOrderResponse(BaseModel):
    order_id: ProductID | None = None
    status: Literal["SUCCESS", "FAILED", "UNKNOWN", "NOT_EXECUTED"]
    product_id: ProductID
    quantity: int = Field(gt=0)
    error: str | None = None
    error_code: str | None = None

    @model_validator(mode="after")
    def failure_has_reason(self):
        if self.status == "FAILED" and not self.error:
            raise ValueError("failed order requires error")
        if self.status == "SUCCESS" and not self.order_id:
            raise ValueError("successful order requires order_id")
        return self


class OrderStatusRequest(BaseModel):
    user_id: ProductID
    idempotency_key: IdempotencyKey


class OrderStatusResponse(BaseModel):
    status: Literal["SUCCESS", "FAILED", "UNKNOWN", "NOT_FOUND"]
    order: PlaceOrderResponse | None = None
    error_code: str | None = None

    @model_validator(mode="after")
    def committed_status_matches_receipt(self):
        if self.status in {"SUCCESS", "FAILED"} and (self.order is None or self.order.status != self.status):
            raise ValueError("committed status requires a matching order receipt")
        if self.status == "NOT_FOUND" and self.order is not None:
            raise ValueError("NOT_FOUND cannot include an order")
        return self


class HealthResponse(BaseModel):
    status: Literal["ok"]


class HealthRequest(BaseModel):
    pass


INPUT_MODELS = {
    "health_check": HealthRequest,
    "get_inventory_stock": StockRequest,
    "get_inventory_batch_stock": BatchStockRequest,
    "search_products": SearchRequest,
    "semantic_search_products": SemanticRequest,
    "place_order": PlaceOrderRequest,
    "get_order_status": OrderStatusRequest,
}
OUTPUT_ADAPTERS = {
    "health_check": TypeAdapter(HealthResponse),
    "get_inventory_stock": TypeAdapter(StockResponse),
    "get_inventory_batch_stock": TypeAdapter(BatchStockResponse),
    "search_products": TypeAdapter(list[Product]),
    "semantic_search_products": TypeAdapter(SemanticResponse),
    "place_order": TypeAdapter(PlaceOrderResponse),
    "get_order_status": TypeAdapter(OrderStatusResponse),
}


def validate_tool_output(name, payload):
    if isinstance(payload, dict) and "result" in payload:
        payload = payload["result"]
    if name == "search_products" and isinstance(payload, dict):
        payload = payload.get("products")
    adapter = OUTPUT_ADAPTERS.get(name)
    if adapter is None:
        return payload
    return adapter.dump_python(adapter.validate_python(payload), mode="json")
