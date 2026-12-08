"""Explicit opt-in only. Not read from HTTP, process env or global settings."""
from pydantic import BaseModel, ConfigDict


class PlannerRuntimeConfig(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True, revalidate_instances='always')
    use_llm_planner: bool = False
