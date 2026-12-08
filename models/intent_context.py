"""Step11 history-only context. No task, budget or executable intent channel."""
import json
from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

Term = Annotated[str, Field(min_length=1, max_length=128, pattern=r'\S')]
Identifier = Annotated[str, Field(min_length=1, max_length=64, pattern=r'\S')]
SoftPreference = Literal['camera', 'battery', 'lightweight', 'student', 'office', 'gaming', 'travel']


class Contract(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True, revalidate_instances='always')


class ProfileIntentMemory(Contract):
    preferred_categories: tuple[Term, ...] = Field(default=(), max_length=16)
    preferred_brands: tuple[Term, ...] = Field(default=(), max_length=16)
    soft_preferences: tuple[SoftPreference, ...] = Field(default=(), max_length=16)


class PreviousCandidate(Contract):
    product_id: Identifier
    category: Term
    price: float = Field(ge=0, allow_inf_nan=False)


class PreviousIntentSummary(Contract):
    categories: tuple[Term, ...] = Field(default=(), max_length=16)
    soft_preferences: tuple[SoftPreference, ...] = Field(default=(), max_length=16)


class SessionIntentMemory(Contract):
    previous_query: str | None = Field(default=None, min_length=1, max_length=2000, pattern=r'\S')
    previous_intent_summary: PreviousIntentSummary | None = None
    previous_candidates: tuple[PreviousCandidate, ...] = Field(default=(), max_length=20)


class IntentMemoryMetadata(Contract):
    record_id: Identifier
    scope: Literal['USER_PROFILE', 'SESSION']
    field: Literal['preferred_categories', 'preferred_brands', 'soft_preferences',
                   'session_query', 'session_candidates', 'session_summary']
    source: Literal['USER_EXPLICIT', 'SYSTEM_OBSERVED']
    timestamp: float = Field(ge=0, allow_inf_nan=False)
    ttl: float = Field(gt=0, le=365*86400, allow_inf_nan=False)
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)
    values: tuple[Term, ...] = Field(default=(), max_length=16)

    @model_validator(mode='after')
    def origins(self):
        profile = self.field in {'preferred_categories', 'preferred_brands', 'soft_preferences'}
        if profile != (self.scope == 'USER_PROFILE'):
            raise ValueError('INTENT_MEMORY_SCOPE_MISMATCH')
        if profile and (self.source != 'USER_EXPLICIT' or not self.values):
            raise ValueError('INTENT_MEMORY_EXPLICIT_SOURCE_REQUIRED')
        if not profile and self.values: raise ValueError('INTENT_MEMORY_VALUES_UNEXPECTED')
        if self.field == 'session_candidates' and self.source != 'SYSTEM_OBSERVED':
            raise ValueError('INTENT_MEMORY_SOURCE_MISMATCH')
        if self.field in {'session_query', 'session_summary'} and self.source != 'USER_EXPLICIT':
            raise ValueError('INTENT_MEMORY_SOURCE_MISMATCH')
        return self


class IntentContext(Contract):
    user_id: Identifier
    session_id: Identifier | None = None
    current_query: str = Field(min_length=1, max_length=2000, pattern=r'\S')
    user_profile_memory: ProfileIntentMemory | None = None
    session_memory: SessionIntentMemory | None = None
    memory_metadata: tuple[IntentMemoryMetadata, ...] = Field(default=(), max_length=32)
    degraded: bool = False
    error_codes: tuple[str, ...] = Field(default=(), max_length=16)

    @model_validator(mode='after')
    def provenance(self):
        if self.session_memory is not None and self.session_id is None:
            raise ValueError('INTENT_MEMORY_SESSION_REQUIRED')
        profile_fields = {'preferred_categories', 'preferred_brands', 'soft_preferences'}
        for field in profile_fields:
            observed = {v for m in self.memory_metadata if m.field == field for v in m.values}
            actual = set(getattr(self.user_profile_memory, field)) if self.user_profile_memory else set()
            if observed != actual: raise ValueError('INTENT_MEMORY_PROVENANCE_MISMATCH')
        for meta_field, attribute in [('session_query', 'previous_query'),
                ('session_candidates', 'previous_candidates'), ('session_summary', 'previous_intent_summary')]:
            present = bool(self.session_memory and getattr(self.session_memory, attribute))
            if present != any(m.field == meta_field for m in self.memory_metadata):
                raise ValueError('INTENT_MEMORY_PROVENANCE_MISMATCH')
            if sum(m.field == meta_field for m in self.memory_metadata) > 1:
                raise ValueError('INTENT_MEMORY_DUPLICATE_SESSION_METADATA')
        if len(json.dumps(self.model_dump(mode='json'), ensure_ascii=False, separators=(',', ':'))) > 8000:
            raise ValueError('INTENT_MEMORY_CHARACTER_BUDGET')
        return self


class IntentMemoryError(ValueError):
    def __init__(self, code: str, cause_code: str | None = None):
        self.code = self.error_code = code
        self.stage = 'QUERY'
        self.cause_code = cause_code or code
        super().__init__(code)
