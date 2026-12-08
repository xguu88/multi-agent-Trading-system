"""Explicit independent Runtime configuration, not production environment flags."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator


class RuntimeConfig(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    mode: Literal['DEMO', 'REALISTIC', 'REALISTIC_FULL'] = 'DEMO'
    enable_ranking: bool = True
    enable_response_guard: bool = True
    enable_plan_guard: bool = True

    @model_validator(mode='after')
    def realistic_requires_guards(self):
        if self.mode in {'REALISTIC', 'REALISTIC_FULL'} and not (self.enable_plan_guard and self.enable_response_guard):
            raise ValueError('REALISTIC_GUARDS_REQUIRED')
        return self
