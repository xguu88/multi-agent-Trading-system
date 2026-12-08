"""Bounded, explicit boundaries for demo identity, memory and attribution."""
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictStr, StrictInt, model_validator


class MemoryPayloadModel(BaseModel):
    # Strict only at the persisted-memory boundary, not across the project.
    # Unknown legacy metadata is ignored, never injected into the prompt.
    model_config = ConfigDict(strict=True, extra="ignore")
    schema_version: StrictInt = Field(default=1, ge=1, le=1)


class SessionRecommendation(MemoryPayloadModel):
    id: StrictStr = Field(min_length=1)
    category: StrictStr = Field(min_length=1)
    price: float = Field(ge=0, allow_inf_nan=False)


class SessionTurn(MemoryPayloadModel):
    need: StrictStr
    # Missing optional collections in older summaries mean empty, not fabricated facts.
    explicit_preferences: list[StrictStr] = Field(default_factory=list)
    recommendations: list[SessionRecommendation] = Field(default_factory=list)


class StoredBehaviorPayload(MemoryPayloadModel):
    """Read contract; deliberately NOT the time-relative ingestion validator."""
    user_id: StrictStr | None = None
    event_id: StrictStr | None = None
    event_type: Literal["view", "click", "preference"] | None = None
    product_id: StrictStr | None = Field(default=None, min_length=1)
    categories: list[StrictStr] = Field(default_factory=list)


class ExplicitPreferences(MemoryPayloadModel):
    categories: list[StrictStr] = Field(default_factory=list)


class HistoricalBehavior(MemoryPayloadModel):
    recent_views: list[StrictStr] = Field(default_factory=list)
    recent_purchases: list[StrictStr] = Field(default_factory=list)


class FeatureSnapshot(MemoryPayloadModel):
    user_id: StrictStr
    source: Literal["sqlite_history", "cold_start"] = "sqlite_history"
    explicit_preferences: ExplicitPreferences = Field(default_factory=ExplicitPreferences)
    historical_behavior: HistoricalBehavior = Field(default_factory=HistoricalBehavior)
    recent_views: list[StrictStr] = Field(default_factory=list)
    recent_purchases: list[StrictStr] = Field(default_factory=list)
    view_count_24h: StrictInt = Field(default=0, ge=0)
    click_count_1h: StrictInt = Field(default=0, ge=0)
    purchase_count_7d: StrictInt = Field(default=0, ge=0)
    cold_start: bool = False


class BehaviorEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")
    event_id: StrictStr = Field(min_length=1, max_length=64)
    user_id: StrictStr = Field(min_length=1, max_length=64)
    event_type: Literal["view", "click", "preference"]
    occurred_at: datetime | None = None  # omitted timestamp is server-assigned, retries stay idempotent
    product_id: StrictStr | None = Field(default=None, min_length=1, max_length=64)
    categories: list[StrictStr] = Field(default_factory=list, max_length=10)

    @model_validator(mode="after")
    def valid_event(self):
        if self.occurred_at is not None:
            if self.occurred_at.tzinfo is None:
                raise ValueError("occurred_at requires a timezone")
            age = datetime.now(timezone.utc).timestamp() - self.occurred_at.timestamp()
            if not -60 <= age <= 7 * 86400:
                raise ValueError("event must be within the last 7 days (60s clock skew)")
        if self.event_type == "preference":
            if not self.categories or self.product_id is not None:
                raise ValueError("preference requires categories, not product_id")
        elif not self.product_id or self.categories:
            raise ValueError("view/click require product_id only")
        if any(not c.strip() or len(c) > 100 for c in self.categories):
            raise ValueError("category must contain 1..100 characters")
        self.categories = list(dict.fromkeys(c.strip() for c in self.categories))
        return self


class FeedbackEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")
    event_id: StrictStr = Field(min_length=1, max_length=64)
    user_id: StrictStr = Field(min_length=1, max_length=64)
    exposure_id: StrictStr = Field(min_length=1, max_length=64)
    kind: Literal["click", "purchase"]
    product_id: StrictStr = Field(min_length=1, max_length=64)
    order_id: StrictStr | None = Field(default=None, min_length=1, max_length=64)

    @model_validator(mode="after")
    def order_required(self):
        if (self.kind == "purchase") != (self.order_id is not None):
            raise ValueError("only purchase feedback requires order_id")
        return self


class WriteStatus(BaseModel):
    status: Literal["saved", "duplicate", "cleared", "updated", "already_rewarded", "settled"]
    count: int = Field(default=0, ge=0)
    degraded: bool = False
    error_code: str | None = None


class MemoryStatus(BaseModel):
    session_id: str | None = None
    restored_turns: int = 0
    degraded: bool = False
    error_codes: list[str] = Field(default_factory=list)


class StrategyStatus(BaseModel):
    experiment_id: str = "recommend_rules_v1"
    mode: Literal["fixed", "thompson", "disabled", "fallback"] = "fallback"
    group: str = "control"
    strategy: Literal["relevance", "value"] = "relevance"
    exposure_id: str | None = None
    degraded: bool = False
    error_code: str | None = None
