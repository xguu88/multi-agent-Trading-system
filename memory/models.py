"""Immutable, bounded facts. Source labels are not evidence of authorization."""
from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Contract(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True, revalidate_instances='always')


Identifier = Annotated[str, Field(min_length=1, max_length=64, pattern=r'\S')]
Term = Annotated[str, Field(min_length=1, max_length=128, pattern=r'\S')]
Timestamp = Annotated[float, Field(ge=0, allow_inf_nan=False)]
MemoryKey = Literal['preferred_categories', 'preferred_brands', 'avoid_category', 'avoid_brand',
    'positive_features', 'negative_features', 'price_range', 'need', 'recent_behavior',
    'recommendation_summary', 'feedback', 'favorite_brand', 'favorite_product', 'risk_preference']


class MemoryScope(str, Enum):
    USER_PROFILE = 'USER_PROFILE'
    SESSION = 'SESSION'
    TASK = 'TASK'


class MemorySource(str, Enum):
    USER_EXPLICIT = 'USER_EXPLICIT'
    USER_FEEDBACK = 'USER_FEEDBACK'
    SYSTEM_OBSERVED = 'SYSTEM_OBSERVED'


class TextValue(Contract):
    kind: Literal['text'] = 'text'
    text: str = Field(min_length=1, max_length=2000)

    @field_validator('text')
    @classmethod
    def nonblank(cls, value):
        if not value.strip(): raise ValueError('MEMORY_EMPTY_TEXT')
        return value


class TermsValue(Contract):
    kind: Literal['terms'] = 'terms'
    terms: tuple[Term, ...] = Field(min_length=1, max_length=16)

    @field_validator('terms')
    @classmethod
    def valid_terms(cls, values):
        if any(not v.strip() for v in values): raise ValueError('MEMORY_EMPTY_TERM')
        # Stable de-duplication of exact normalized facts; never infer a synonym.
        result, seen = [], set()
        for value in values:
            if value.strip().casefold() not in seen:
                result.append(value.strip()); seen.add(value.strip().casefold())
        return tuple(result)


class BudgetValue(Contract):
    kind: Literal['budget'] = 'budget'
    minimum: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    maximum: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    @model_validator(mode='after')
    def ordered(self):
        if self.minimum is None and self.maximum is None:
            raise ValueError('MEMORY_EMPTY_BUDGET')
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError('MEMORY_BUDGET_CONFLICT')
        return self


class BehaviorValue(Contract):
    kind: Literal['behavior'] = 'behavior'
    event_type: Literal['view', 'click', 'purchase']
    product_id: Identifier
    occurred_at: Timestamp


class RecommendedProduct(Contract):
    product_id: Identifier
    category: Term
    price: float = Field(ge=0, allow_inf_nan=False)


class FeedbackValue(Contract):
    kind: Literal['feedback'] = 'feedback'
    product_id: Identifier
    feedback_type: Literal['like', 'dislike', 'rating']
    rating: float | None = Field(default=None, ge=0, le=5, allow_inf_nan=False)

    @model_validator(mode='after')
    def rating_contract(self):
        if (self.feedback_type == 'rating') != (self.rating is not None):
            raise ValueError('MEMORY_FEEDBACK_RATING_INVALID')
        return self


class RecommendationValue(Contract):
    kind: Literal['recommendation'] = 'recommendation'
    products: tuple[RecommendedProduct, ...] = Field(max_length=20)


MemoryValue = Annotated[TextValue | TermsValue | BudgetValue | BehaviorValue | RecommendationValue | FeedbackValue,
                        Field(discriminator='kind')]


class MemoryRecord(Contract):
    id: Identifier
    user_id: Identifier
    scope: MemoryScope
    session_id: Identifier | None = None
    task_id: Identifier | None = None
    key: MemoryKey
    value: MemoryValue
    source: MemorySource
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)
    created_at: Timestamp
    expire_at: Timestamp

    @field_validator('id', 'user_id', 'session_id', 'task_id')
    @classmethod
    def nonblank_ids(cls, value):
        if value is not None and not value.strip(): raise ValueError('MEMORY_EMPTY_ID')
        return value

    @model_validator(mode='after')
    def relationships(self):
        if self.expire_at <= self.created_at: raise ValueError('MEMORY_INVALID_EXPIRY')
        if self.scope == MemoryScope.USER_PROFILE and (self.session_id or self.task_id):
            raise ValueError('MEMORY_SCOPE_MISMATCH')
        if self.scope == MemoryScope.USER_PROFILE and self.key == 'need':
            raise ValueError('MEMORY_TEMPORARY_NEED_NOT_PROFILE')
        if self.scope == MemoryScope.SESSION and (not self.session_id or self.task_id):
            raise ValueError('MEMORY_SCOPE_MISMATCH')
        if self.scope == MemoryScope.TASK and (not self.session_id or not self.task_id):
            raise ValueError('MEMORY_SCOPE_MISMATCH')
        expected = {'price_range': BudgetValue, 'need': TextValue,
            'recent_behavior': BehaviorValue, 'recommendation_summary': RecommendationValue, 'feedback': FeedbackValue}
        if not isinstance(self.value, expected.get(self.key, TermsValue)):
            raise ValueError('MEMORY_VALUE_KEY_MISMATCH')
        if self.key == 'risk_preference': raise ValueError('MEMORY_HIGH_RISK_INFERENCE')
        if self.key in {'recent_behavior', 'recommendation_summary'}:
            if self.source != MemorySource.SYSTEM_OBSERVED: raise ValueError('MEMORY_SOURCE_MISMATCH')
        elif self.key == 'feedback':
            if self.source != MemorySource.USER_FEEDBACK: raise ValueError('MEMORY_SOURCE_MISMATCH')
        elif self.source != MemorySource.USER_EXPLICIT:
            raise ValueError('MEMORY_INFERRED_PREFERENCE_FORBIDDEN')
        return self


class ConversationContext(Contract):
    user_id: Identifier
    session_id: Identifier
    records: tuple[MemoryRecord, ...] = Field(default=(), max_length=64)

    @model_validator(mode='after')
    def owners(self):
        if any(r.user_id != self.user_id or r.session_id != self.session_id or
               r.scope != MemoryScope.SESSION for r in self.records):
            raise ValueError('MEMORY_OWNER_MISMATCH')
        return self


class TaskContext(Contract):
    user_id: Identifier
    session_id: Identifier
    task_id: Identifier
    intent_summary: str | None = Field(default=None, min_length=1, max_length=2000)
    constraints: tuple[MemoryRecord, ...] = Field(default=(), max_length=32)
    pending_action: str | None = Field(default=None, pattern=r'^[A-Z][A-Z0-9_]{0,63}$')
    status: Literal['ACTIVE', 'WAITING', 'COMPLETED'] = 'ACTIVE'
    created_at: Timestamp
    expire_at: Timestamp

    @model_validator(mode='after')
    def owners(self):
        if self.expire_at <= self.created_at: raise ValueError('MEMORY_INVALID_EXPIRY')
        if any(r.user_id != self.user_id or r.session_id != self.session_id or
               r.task_id != self.task_id or r.scope != MemoryScope.TASK for r in self.constraints):
            raise ValueError('MEMORY_OWNER_MISMATCH')
        return self


class MemoryLayerError(RuntimeError):
    def __init__(self, code: str):
        self.code = self.error_code = self.cause_code = code
        self.stage = 'MEMORY'
        super().__init__(code)
