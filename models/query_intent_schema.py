"""Isolated Stage 5.2 contracts; not registered in any HTTP or Agent response."""
from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

QueryText = Annotated[str, Field(min_length=1, max_length=2000)]
Term = Annotated[str, Field(min_length=1, max_length=128)]
Terms = Annotated[list[Term], Field(max_length=16)]
Money = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Question = Annotated[str, Field(min_length=1, max_length=256)]
ClarificationReason = Literal[
    'unsupported_bundle_budget', 'price_conflict', 'brand_conflict',
    'feature_conflict', 'unknown_category', 'unsupported_price',
    'ambiguous_price', 'ambiguous_negation', 'unresolved_negation',
    'unsupported_category_exclusion', 'unrecognized_requirement',
]


class NaturalLanguageRequest(BaseModel):
    """Message-only parsing boundary, deliberately not a future Chat API request."""
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    message: QueryText

    @field_validator('message')
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError('QUERY_EMPTY')
        return value  # Preserve the full input including whitespace and tail facts.


class ValidatedUserIntent(BaseModel):
    """Structural validity is not proof of complete natural-language understanding."""
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    raw_query: QueryText
    effective_query: QueryText
    categories: Terms = Field(default_factory=list)
    brands: Terms = Field(default_factory=list)
    excluded_brands: Terms = Field(default_factory=list)
    price_min: Money | None = None
    price_max: Money | None = None
    positive_features: Terms = Field(default_factory=list)
    negative_features: Terms = Field(default_factory=list)
    occasion: Term | None = None
    needs_clarification: bool = False
    clarification_question: Question | None = None
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)
    source: Literal['RULE', 'LLM', 'HYBRID']

    @field_validator('needs_clarification', mode='before')
    @classmethod
    def actual_bool(cls, value):
        # Literal[True] in a subclass otherwise accepts the equal integer 1.
        if type(value) is not bool:
            raise ValueError('INTENT_CLARIFICATION_BOOLEAN_REQUIRED')
        return value

    @field_validator('raw_query', 'effective_query', 'occasion', 'clarification_question')
    @classmethod
    def nonblank(cls, value):
        if value is not None and not value.strip():
            raise ValueError('INTENT_EMPTY_TEXT')
        return value

    @field_validator('categories', 'brands', 'excluded_brands',
                     'positive_features', 'negative_features')
    @classmethod
    def unique_terms(cls, values):
        result, seen = [], set()
        for value in values:
            value = value.strip()
            if not value:
                raise ValueError('INTENT_EMPTY_TERM')
            if value.casefold() not in seen:
                result.append(value)
                seen.add(value.casefold())
        return result

    @model_validator(mode='after')
    def relationships(self):
        if self.price_min is not None and self.price_max is not None:
            if self.price_min > self.price_max:
                raise ValueError('INTENT_PRICE_RANGE_CONFLICT')
        if {v.casefold() for v in self.brands} & {v.casefold() for v in self.excluded_brands}:
            raise ValueError('INTENT_BRAND_CONFLICT')
        if {v.casefold() for v in self.positive_features} & {v.casefold() for v in self.negative_features}:
            raise ValueError('INTENT_FEATURE_CONFLICT')
        if self.needs_clarification:
            if self.clarification_question is None:
                raise ValueError('INTENT_CLARIFICATION_REQUIRED')
        elif self.clarification_question is not None:
            raise ValueError('INTENT_UNEXPECTED_CLARIFICATION')
        return self


class ClarificationResult(ValidatedUserIntent):
    """Non-actionable result; no disputed partial constraints are released."""
    needs_clarification: Literal[True] = True
    clarification_question: Question
    reason: ClarificationReason

    @model_validator(mode='after')
    def non_actionable(self):
        if (self.categories or self.brands or self.excluded_brands
                or self.price_min is not None or self.price_max is not None
                or self.positive_features or self.negative_features or self.occasion):
            raise ValueError('CLARIFICATION_MUST_NOT_RELEASE_PARTIAL_CONSTRAINTS')
        return self
