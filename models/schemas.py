from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal
import math

from pydantic import (BaseModel, ConfigDict, Field, StrictStr, TypeAdapter, ValidationInfo,
                      field_validator, model_serializer, model_validator)
from models.memory_schemas import MemoryStatus, StrategyStatus
from models.request_context import RecommendationContext, validate_context


class UserSegment(str, Enum):
    NEW_USER = "new_user"
    ACTIVE = "active"
    HIGH_VALUE = "high_value"
    PRICE_SENSITIVE = "price_sensitive"
    CHURN_RISK = "churn_risk"


class UserProfile(BaseModel):
    user_id: str
    age: int | None = None
    gender: str | None = None
    city: str | None = None
    segments: list[UserSegment] = Field(default_factory=list)
    preferred_categories: list[str] = Field(default_factory=list)
    price_range: tuple[float, float] = (0.0, 10000.0)
    recent_views: list[str] = Field(default_factory=list)
    recent_purchases: list[str] = Field(default_factory=list)
    rfm_score: dict[str, float] = Field(default_factory=dict)
    real_time_tags: dict[str, Any] = Field(default_factory=dict)

    @field_validator("price_range")
    @classmethod
    def valid_price_range(cls, value):
        if not all(math.isfinite(v) and v >= 0 for v in value) or value[0] > value[1]:
            raise ValueError("price_range must be finite, nonnegative and ordered")
        return value

    @field_validator("rfm_score")
    @classmethod
    def valid_normalized_rfm(cls, value):
        # These three keys are normalized by FeatureStore._compute_rfm and the prompt.
        for key in ("recency", "frequency", "monetary"):
            if key in value and not 0 <= value[key] <= 1:
                raise ValueError(f"rfm_score.{key} must be within [0, 1]")
        return value


class Product(BaseModel):
    product_id: str
    name: str
    category: str
    price: float = Field(ge=0, allow_inf_nan=False)
    description: str = ""
    brand: str = ""
    seller_id: str = ""
    stock: int = Field(default=0, ge=0)
    tags: list[str] = Field(default_factory=list)
    score: float = Field(default=0.0, allow_inf_nan=False)
    image_url: str = ""


class RecommendationRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=64)
    session_id: str | None = Field(default=None, min_length=1, max_length=64)
    scene: str = Field(default="homepage", max_length=2000)
    # Catalog is small; bound API output and downstream recall/LLM work.
    num_items: int = Field(default=10, gt=0, le=20)
    context: dict[str, Any] = Field(default_factory=dict,
        json_schema_extra=RecommendationContext.model_json_schema())

    @field_validator("context")
    @classmethod
    def bounded_context(cls, value):
        return validate_context(value)


class OrderRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=64)
    product_id: str = Field(min_length=1, max_length=64)
    quantity: int = Field(gt=0)


class OrderResponse(BaseModel):
    order_id: str
    status: str
    product_id: str
    quantity: int


class AgentResult(BaseModel):
    agent_name: str
    success: bool = True
    latency_ms: float = 0.0
    error: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)
    confidence: float = 1.0
    degraded: bool = False
    error_code: str | None = None


class MarketingCopy(BaseModel):
    product_id: StrictStr = Field(min_length=1)
    copy_text: StrictStr = Field(alias="copy", min_length=1)

    @field_validator("product_id", "copy_text")
    @classmethod
    def nonblank(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value


class UserProfileResult(AgentResult):
    agent_name: str = "user_profile"
    profile: UserProfile | None = None


class ProductRecResult(AgentResult):
    agent_name: str = "product_rec"
    products: list[Product] = Field(default_factory=list)
    recall_strategy: str = ""


class MarketingCopyResult(AgentResult):
    agent_name: str = "marketing_copy"
    copies: list[dict[str, str]] = Field(default_factory=list)
    prompt_template_used: str = ""

    @field_validator("copies", mode="before")
    @classmethod
    def validate_copies(cls, value):
        return [item.model_dump(by_alias=True) for item in TypeAdapter(list[MarketingCopy]).validate_python(value)]


class StockState(BaseModel):
    stock: int | None = Field(default=None, ge=0, strict=True)
    status: Literal["confirmed_in_stock", "degraded_in_stock", "out_of_stock", "unknown"]
    source: Literal["database", "redis", "product_stock", "mcp_unspecified", "unknown"]

    @model_validator(mode="after")
    def consistent_state(self):
        if self.status == "unknown" and self.stock is not None:
            raise ValueError("unknown stock must not assert a quantity")
        if self.status.endswith("in_stock") and (self.stock is None or self.stock <= 0):
            raise ValueError("in-stock state requires positive stock")
        if self.status == "out_of_stock" and self.stock != 0:
            raise ValueError("out-of-stock state requires zero stock")
        return self


class InventoryResult(AgentResult):
    agent_name: str = "inventory"
    available_products: list[str] = Field(default_factory=list)
    low_stock_alerts: list[dict[str, Any]] = Field(default_factory=list)
    purchase_limits: dict[str, int] = Field(default_factory=dict)
    stock_states: dict[str, StockState] = Field(default_factory=dict)

    @model_validator(mode="after")
    def available_states_are_allowed(self):
        if len(self.available_products) != len(set(self.available_products)):
            raise ValueError("available product IDs must be unique")
        if self.stock_states:
            for pid in self.available_products:
                state = self.stock_states.get(pid)
                if state is None or state.status not in {"confirmed_in_stock", "degraded_in_stock"}:
                    raise ValueError("available IDs must have an allowed stock state")
        return self


class PublicProfile(BaseModel):
    """Recommendation summary, not the internal demographic/behavior record."""
    user_id: str
    segments: list[UserSegment] = Field(default_factory=list)
    preferred_categories: list[str] = Field(default_factory=list)
    price_range: tuple[float, float] = (0.0, 10000.0)

    @field_validator("price_range")
    @classmethod
    def valid_price_range(cls, value):
        return UserProfile.valid_price_range(value)


class PublicLowStockAlert(BaseModel):
    product_id: str
    name: str
    current_stock: int = Field(ge=0)
    level: Literal["critical", "warning"]
    action: Literal["urgent_restock", "plan_restock"]


class PublicOrder(BaseModel):
    order_id: str | None = None
    status: Literal["SUCCESS", "FAILED", "UNKNOWN", "NOT_EXECUTED"]
    product_id: str
    quantity: int = Field(gt=0)

    @model_validator(mode="after")
    def successful_order_has_id(self):
        if self.status == "SUCCESS" and not self.order_id:
            raise ValueError("successful public order requires order_id")
        return self


class PublicHardConstraints(BaseModel):
    category: str | None = None
    min_price: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    max_price: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    brand: str | None = None


class PublicAgentData(BaseModel):
    """Allowlisted operational metadata; raw generation/history/debug is internal."""
    generation_attempts: int | None = Field(default=None, ge=0)
    memory_degraded: bool | None = None
    memory_error_code: str | None = None
    memory_source: str | None = None
    candidate_count: int | None = Field(default=None, ge=0)
    executed_strategy: str | None = None
    rag_used: bool | None = None
    reranked: int | None = Field(default=None, ge=0)
    no_matching_products: bool | None = None
    hard_constraints: PublicHardConstraints | None = None
    semantic_preferences: list[str] | None = None
    total_checked: int | None = Field(default=None, ge=0)
    available_count: int | None = Field(default=None, ge=0)
    alert_count: int | None = Field(default=None, ge=0)
    stock_states: dict[str, StockState] | None = None
    order: PublicOrder | None = None

    @model_serializer(mode="wrap")
    def sparse_metadata(self, handler):
        # Preserve the existing sparse JSON object shape, including data={}.
        return {key: value for key, value in handler(self).items() if value is not None}


class PublicAgentResult(BaseModel):
    """Explicit public contract; NOT an internal AgentResult replacement."""
    model_config = ConfigDict(extra="ignore")
    agent_name: str
    success: bool = True
    latency_ms: float = 0.0
    error: str | None = None
    data: PublicAgentData = Field(default_factory=PublicAgentData)
    confidence: float = 1.0
    degraded: bool = False
    error_code: str | None = None

    @field_validator("error", mode="before")
    @classmethod
    def safe_error(cls, value):
        # Retain machine codes/status, never publish arbitrary exception contents.
        return "Agent execution failed or degraded" if value is not None else None


class PublicUserProfileResult(PublicAgentResult):
    agent_name: Literal["user_profile"] = "user_profile"
    profile: PublicProfile | None = None


class PublicProductRecResult(PublicAgentResult):
    agent_name: Literal["product_rec"] = "product_rec"
    products: list[Product] = Field(default_factory=list)
    recall_strategy: str = ""


class PublicInventoryResult(PublicAgentResult):
    agent_name: Literal["inventory"] = "inventory"
    available_products: list[str] = Field(default_factory=list)
    low_stock_alerts: list[PublicLowStockAlert] = Field(default_factory=list)
    purchase_limits: dict[str, int] = Field(default_factory=dict)
    stock_states: dict[str, StockState] = Field(default_factory=dict)


class PublicMarketingCopy(MarketingCopy):
    @model_serializer(mode="wrap")
    def public_copy(self, handler):
        # Alias output also for plain model_dump on supported Pydantic >=2.10.
        return {"product_id": self.product_id, "copy": self.copy_text}


class PublicMarketingCopyResult(PublicAgentResult):
    agent_name: Literal["marketing_copy"] = "marketing_copy"
    copies: list[PublicMarketingCopy] = Field(default_factory=list)
    prompt_template_used: str = ""


class PublicOrderResult(PublicAgentResult):
    agent_name: Literal["order"] = "order"
    order: PublicOrder | None = None


PublicResult = (PublicUserProfileResult | PublicProductRecResult | PublicInventoryResult |
                PublicMarketingCopyResult | PublicOrderResult | PublicAgentResult)

_PUBLIC_RESULT_MODELS = {
    "user_profile": PublicUserProfileResult, "product_rec": PublicProductRecResult,
    "inventory": PublicInventoryResult, "marketing_copy": PublicMarketingCopyResult,
    "order": PublicOrderResult,
}


def public_agent_result(value):
    """Rebuild declared DTOs so future internal subclass fields cannot escape.

    The projection is also used for already-public JSON/model inputs. Validation
    errors propagate at the response boundary; this function never runs Agents.
    """
    payload = value.model_dump() if isinstance(value, BaseModel) else value
    if not isinstance(payload, dict):
        raise ValueError("agent result must be an object")
    model = _PUBLIC_RESULT_MODELS.get(payload.get("agent_name"), PublicAgentResult)
    return model.model_validate(payload)


class RecommendationResponse(BaseModel):
    request_id: str
    user_id: str
    products: list[Product] = Field(default_factory=list) #products：强类型，列表元素必须是ProductPydantic 模型，会自动校验
    marketing_copies: list[dict[str, str]] = Field(default_factory=list)
    experiment_group: str = "control"
    agent_results: dict[str, PublicResult] = Field(default_factory=dict)
    total_latency_ms: float = 0.0
    timestamp: datetime = Field(default_factory=datetime.now)
    # Additive metadata; old request/response fields retain their meaning.
    memory: "MemoryStatus | None" = None
    experiment: "StrategyStatus | None" = None

    @field_validator("agent_results", mode="before")
    @classmethod
    def project_public_results(cls, value):
        if not isinstance(value, dict):
            raise ValueError("agent_results must be an object")
        return {name: public_agent_result(result) for name, result in value.items()}

    @field_validator("products", mode="before")
    @classmethod
    def revalidate_products(cls, value):
        # Recheck model_copy/assignment changes at the final boundary.
        return [Product.model_validate(p.model_dump() if isinstance(p, Product) else p) for p in value]

    @field_validator("marketing_copies", mode="before")
    @classmethod
    def validate_copies(cls, value):
        return [item.model_dump(by_alias=True) for item in TypeAdapter(list[MarketingCopy]).validate_python(value)]

    @model_validator(mode="after")
    def valid_relationships(self, info: ValidationInfo):
        ids = [p.product_id for p in self.products]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate recommended product IDs")
        copy_ids = [c["product_id"] for c in self.marketing_copies]
        if len(copy_ids) != len(set(copy_ids)) or not set(copy_ids) <= set(ids):
            raise ValueError("copy IDs must be unique and belong to final products")
        allowed = (info.context or {}).get("inventory_allowed_ids")
        if allowed is not None and not set(ids) <= set(allowed):
            raise ValueError("final products must be inventory-allowed")
        return self
