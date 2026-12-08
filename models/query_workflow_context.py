"""Internal request-local compatibility contracts; never public response DTOs."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from models.planner_schema import ExecutionPlan, StepName, TaskType
from models.schemas import UserProfile


class QueryWorkflowContext(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True,
                              revalidate_instances='always')
    user_profile: UserProfile | None = None
    strategy: Literal['relevance', 'value'] | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)
    scene: str = Field(default='search', max_length=2000)
    request_source: str | None = Field(default=None, min_length=1, max_length=128)


class HomepageExecutionPlan(ExecutionPlan):
    """Empty intent is valid ONLY for an explicitly marked homepage plan."""
    homepage: Literal[True] = True

    @model_validator(mode='after')
    def consistent_plan(self):
        value = self.intent
        if (value.raw_query != 'homepage' or value.effective_query != 'homepage'
                or value.needs_clarification or value.categories or value.brands
                or value.excluded_brands or value.positive_features or value.negative_features
                or value.price_min is not None or value.price_max is not None
                or value.occasion is not None or value.source != 'RULE'
                or value.confidence != 0.0):
            raise ValueError('PLAN_INVALID_HOMEPAGE_INTENT')
        expected = [StepName.PRODUCT_RETRIEVAL]
        if self.need_inventory:
            expected.append(StepName.INVENTORY_CHECK)
        if self.need_marketing:
            expected.append(StepName.MARKETING_GENERATION)
        if (self.task_type is not TaskType.RECOMMEND or self.need_order
                or self.confidence != value.confidence
                or [step.step_name for step in self.steps] != expected):
            raise ValueError('PLAN_INVALID_HOMEPAGE_STEPS')
        return self
