"""Bound unverified self-report; never accept credentials or client memory."""
import json
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictStr, model_validator


ShortText = Annotated[StrictStr, Field(min_length=1, max_length=128)]
TextList = Annotated[list[ShortText], Field(max_length=16)]


class RecommendationContext(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    preferred_categories: TextList = Field(default_factory=list)
    preferred_brands: TextList = Field(default_factory=list)
    interests: TextList = Field(default_factory=list)
    style: ShortText | None = None
    occasion: ShortText | None = None
    price_range: list[Annotated[float, Field(ge=0, allow_inf_nan=False)]] | None = Field(
        default=None, min_length=2, max_length=2)

    @model_validator(mode="after")
    def bounded(self):
        if self.price_range and self.price_range[0] > self.price_range[1]:
            raise ValueError("price_range must be ordered")
        # Character budget, not tokens. Select whole fields; never slice JSON.
        if len(json.dumps(self.model_dump(exclude_unset=True), ensure_ascii=False)) > 2000:
            raise ValueError("context exceeds character budget")
        return self


def validate_context(value: dict) -> dict:
    return RecommendationContext.model_validate(value).model_dump(exclude_unset=True)
