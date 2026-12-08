"""Internal production-shaped capture; not an HTTP DTO or trusted identity."""
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class WorkflowMirrorRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True, revalidate_instances='always')
    request_id: str = Field(min_length=1, max_length=64)
    user_id: str = Field(min_length=1, max_length=64)
    scene: Literal['search','homepage']
    query: str = Field(default='', max_length=2000)
    top_k: int = Field(default=10, ge=1, le=20)
    timestamp: datetime

    @field_validator('request_id','user_id')
    @classmethod
    def nonblank(cls,value):
        if not value.strip():
            raise ValueError('MIRROR_ID_EMPTY')
        return value

    @field_validator('timestamp')
    @classmethod
    def timezone_required(cls,value):
        if value.utcoffset() is None:
            raise ValueError('MIRROR_TIMESTAMP_TIMEZONE_REQUIRED')
        return value  # capture time, not an authorization or freshness proof

    @model_validator(mode='after')
    def search_query_required(self):
        if self.scene == 'search' and not self.query.strip():
            raise ValueError('MIRROR_SEARCH_QUERY_REQUIRED')
        return self
