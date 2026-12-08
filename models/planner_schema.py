"""Stage 5.4 typed, declaration-only plans; not a production scheduling schema."""
from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from models.query_intent_schema import ClarificationResult, ValidatedUserIntent


class StepName(str, Enum):
    PRODUCT_RETRIEVAL = 'PRODUCT_RETRIEVAL'
    INVENTORY_CHECK = 'INVENTORY_CHECK'
    MARKETING_GENERATION = 'MARKETING_GENERATION'
    ORDER_CREATE = 'ORDER_CREATE'


class TaskType(str, Enum):
    RECOMMEND = 'RECOMMEND'
    ORDER = 'ORDER'
    QUERY = 'QUERY'


def validate_intent(intent: ValidatedUserIntent) -> ValidatedUserIntent:
    """Recheck constructed/copied or nested-mutated models; preserve clarification."""
    if not isinstance(intent, ValidatedUserIntent):
        raise ValueError('PLAN_TYPED_INTENT_REQUIRED')
    model = ClarificationResult if isinstance(intent, ClarificationResult) else ValidatedUserIntent
    return model.model_validate(intent.model_dump(warnings=False))


class ExecutionStep(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True,
                              revalidate_instances='always')
    step_name: StepName


class ExecutionPlan(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True,
                              revalidate_instances='always')
    intent: ValidatedUserIntent
    task_type: TaskType
    steps: list[ExecutionStep] = Field(min_length=1, max_length=4)
    need_inventory: bool
    need_marketing: bool
    need_order: bool
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)

    @field_validator('intent', mode='before')
    @classmethod
    def recheck_intent(cls, value):
        # Typed inputs are revalidated; JSON objects use the nested model schema.
        return validate_intent(value) if isinstance(value, ValidatedUserIntent) else value

    @model_validator(mode='after')
    def consistent_plan(self):
        if self.intent.needs_clarification:
            raise ValueError('PLAN_NEEDS_CLARIFICATION')
        if not (self.intent.categories or self.intent.positive_features):
            raise ValueError('PLAN_EMPTY_TARGET')
        # Enum members are reserved, not proof of supported/order-authorized tasks.
        if self.task_type is not TaskType.RECOMMEND or self.need_order:
            raise ValueError('PLAN_TASK_NOT_SUPPORTED')
        expected = [StepName.PRODUCT_RETRIEVAL]
        if self.need_inventory:
            expected.append(StepName.INVENTORY_CHECK)
        if self.need_marketing:
            expected.append(StepName.MARKETING_GENERATION)
        if [step.step_name for step in self.steps] != expected:
            raise ValueError('PLAN_STEPS_FLAGS_OR_ORDER_INVALID')
        if self.confidence != self.intent.confidence:
            raise ValueError('PLAN_CONFIDENCE_MISMATCH')
        return self


# Step9 proposal contract. The existing ExecutionPlan/Step5 proposal remain
# independent: this is untrusted data, not a replacement execution model.
class PlannerInputReferences(BaseModel):
    """Symbolic assertions about existing server Bindings, never literal facts."""
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True,
                              revalidate_instances='always')
    query: str | None = Field(default=None, pattern=r'^intent\.effective_query$')
    num_items: str | None = Field(default=None, pattern=r'^context\.top_k$')
    user_profile: str | None = Field(default=None, pattern=r'^context\.user_profile$')
    strategy: str | None = Field(default=None, pattern=r'^context\.strategy$')
    products: str | None = Field(default=None,
        pattern=r'^results\.(products|inventory\.available_products)$')


class PlannerStep(BaseModel):
    model_config = PlannerInputReferences.model_config
    capability_name: str = Field(pattern=r'^[a-z][a-z0-9_]{0,63}$')
    inputs: PlannerInputReferences
    depends_on: list[str] = Field(max_length=10)


class PlannerDependency(BaseModel):
    model_config = PlannerInputReferences.model_config
    before: str = Field(pattern=r'^[a-z][a-z0-9_]{0,63}$')
    after: str = Field(pattern=r'^[a-z][a-z0-9_]{0,63}$')


class PlannerProposal(BaseModel):
    """Registry admission belongs to the Guard, not field-name validation."""
    model_config = PlannerInputReferences.model_config
    task_type: str = Field(pattern=r'^(recommend|clarification|reject)$',
        json_schema_extra={'enum': ['recommend', 'clarification', 'reject']})
    steps: list[PlannerStep] = Field(max_length=10)
    dependencies: list[PlannerDependency] = Field(max_length=45)
    reasoning_summary: str = Field(min_length=1, max_length=512)
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)
