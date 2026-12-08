"""Internal runtime request, not an HTTP DTO or authenticated principal."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class WorkflowRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True, revalidate_instances='always')
    message: str = Field(default='', max_length=2000)
    scene: Literal['search', 'homepage'] = 'search'
    user_id: str | None = Field(default=None, min_length=1, max_length=64)
    top_k: int | None = Field(default=None, ge=1, le=20)

    @field_validator('user_id')
    @classmethod
    def nonblank_identity_hint(cls, value):
        if value is not None and not value.strip():
            raise ValueError('WORKFLOW_USER_ID_EMPTY')
        return value

    @model_validator(mode='after')
    def search_requires_message(self):
        if self.scene == 'search' and not self.message.strip():
            raise ValueError('WORKFLOW_QUERY_EMPTY')
        return self
