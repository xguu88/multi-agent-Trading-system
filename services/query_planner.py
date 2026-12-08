"""Pure planning policy. No parsing, execution, storage, transport or LLM."""
from __future__ import annotations

from pydantic import ValidationError

from models.planner_schema import ExecutionPlan, ExecutionStep, StepName, TaskType, validate_intent
from models.query_intent_schema import ValidatedUserIntent
from models.query_workflow_context import HomepageExecutionPlan, QueryWorkflowContext
from models.workflow_execution_context import validate_execution_context


class PlannerError(ValueError):
    """Known planning rejection, with no sensitive intent in its message."""
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


class QueryPlanner:
    def __init__(self, *, need_inventory: bool = True, need_marketing: bool = True):
        # These are explicit isolation policy flags, not production bypass controls.
        if type(need_inventory) is not bool or type(need_marketing) is not bool:
            raise ValueError('PLAN_INVALID_POLICY')
        self.need_inventory = need_inventory
        self.need_marketing = need_marketing

    def plan(self, intent: ValidatedUserIntent | None = None, *,
             context: QueryWorkflowContext | None = None) -> ExecutionPlan:
        if context is not None:
            if not isinstance(context, QueryWorkflowContext):
                raise PlannerError('PLAN_INVALID_CONTEXT')
            context = validate_execution_context(context)
        # Homepage is context-driven, not a parser exception or fabricated target.
        if intent is None and context is not None and context.scene == 'homepage':
            value = ValidatedUserIntent(raw_query='homepage', effective_query='homepage',
                                        confidence=0.0, source='RULE')
            steps = [ExecutionStep(step_name=StepName.PRODUCT_RETRIEVAL)]
            if self.need_inventory:
                steps.append(ExecutionStep(step_name=StepName.INVENTORY_CHECK))
            if self.need_marketing:
                steps.append(ExecutionStep(step_name=StepName.MARKETING_GENERATION))
            return HomepageExecutionPlan(intent=value, task_type=TaskType.RECOMMEND,
                steps=steps, need_inventory=self.need_inventory, need_marketing=self.need_marketing,
                need_order=False, confidence=0.0)
        try:
            value = validate_intent(intent)
        except (ValidationError, ValueError) as exc:
            raise PlannerError('PLAN_INVALID_INTENT') from exc
        if value.needs_clarification:
            raise PlannerError('PLANNER_NEEDS_CLARIFICATION')
        if not (value.categories or value.positive_features):
            raise PlannerError('PLAN_INVALID_INTENT')
        steps = [ExecutionStep(step_name=StepName.PRODUCT_RETRIEVAL)]
        if self.need_inventory:
            steps.append(ExecutionStep(step_name=StepName.INVENTORY_CHECK))
        if self.need_marketing:
            steps.append(ExecutionStep(step_name=StepName.MARKETING_GENERATION))
        # Never read raw_query to infer a purchase action: no order field exists.
        return ExecutionPlan(intent=value, task_type=TaskType.RECOMMEND, steps=steps,
            need_inventory=self.need_inventory, need_marketing=self.need_marketing,
            need_order=False, confidence=value.confidence)
