"""Read-only plan admission policy, not a planner or authorization service."""
from enum import Enum

from pydantic import ValidationError
from pydantic_core import PydanticSerializationError

from models.execution_plan_guard import (
    ExecutionPlanViolation, ExecutionPlanGuardResult, ValidatedExecutionPlan)
from models.planner_schema import ExecutionPlan, TaskType, validate_intent
from models.query_intent_schema import ValidatedUserIntent
from models.query_workflow_context import HomepageExecutionPlan

MESSAGES = {
    'UNKNOWN_PLAN_STEP': 'Unknown plan step.',
    'INVALID_STEP_ORDER': 'Invalid step order.',
    'MISSING_PRODUCT_DEPENDENCY': 'Missing product dependency.',
    'MISSING_ORDER_DEPENDENCY': 'Missing order dependencies.',
    'DUPLICATE_PLAN_STEP': 'Duplicate plan step.',
    'EMPTY_EXECUTION_PLAN': 'Execution plan is empty.',
    'INTENT_PLAN_MISMATCH': 'Intent and plan are inconsistent.',
    'PLAN_TOO_COMPLEX': 'Execution plan exceeds step limit.',
    'PLAN_SCHEMA_ERROR': 'Execution plan schema is invalid.',
}
ALLOWED = {'PRODUCT_RETRIEVAL', 'INVENTORY_CHECK', 'MARKETING_GENERATION', 'ORDER', 'ORDER_CREATE'}
POSITION = {'PRODUCT_RETRIEVAL':0, 'INVENTORY_CHECK':1, 'MARKETING_GENERATION':2, 'ORDER':3}


class ExecutionPlanGuard:
    def __init__(self, *, max_steps: int = 10):
        if type(max_steps) is not int or not 1 <= max_steps <= 10:
            raise ValueError('PLAN_GUARD_INVALID_LIMIT')
        self.max_steps = max_steps

    def validate(self, plan: ExecutionPlan, intent: ValidatedUserIntent) -> ExecutionPlanGuardResult:
        violations = []
        def reject(code, step=None):
            if len(violations) < 32:
                violations.append(ExecutionPlanViolation(violation_code=code,
                    step=step, message=MESSAGES[code]))
        if not isinstance(plan, ExecutionPlan):
            reject('PLAN_SCHEMA_ERROR')
            return self._failure(violations)
        steps = getattr(plan, 'steps', None)
        if not isinstance(steps, list):
            reject('PLAN_SCHEMA_ERROR')
            return self._failure(violations)
        if not steps:
            reject('EMPTY_EXECUTION_PLAN')
            return self._failure(violations)
        if len(steps) > self.max_steps:
            reject('PLAN_TOO_COMPLEX')
        names = []
        # Plans exceeding the admission cap already fail; bound inspection too.
        for step in steps[:self.max_steps + 1]:
            name = getattr(step, 'step_name', None)
            name = name.value if isinstance(name, Enum) else name
            if not isinstance(name, str) or name not in ALLOWED:
                reject('UNKNOWN_PLAN_STEP', 'UNKNOWN')
                continue
            names.append('ORDER' if name == 'ORDER_CREATE' else name)
        positions = [POSITION[name] for name in names]
        if positions != sorted(positions):
            reject('INVALID_STEP_ORDER')
        preceding = set()
        for name in names:
            if name in preceding:
                reject('DUPLICATE_PLAN_STEP', name)
            if name in {'INVENTORY_CHECK', 'MARKETING_GENERATION'} and 'PRODUCT_RETRIEVAL' not in preceding:
                reject('MISSING_PRODUCT_DEPENDENCY', name)
            if name == 'ORDER' and not {'PRODUCT_RETRIEVAL','INVENTORY_CHECK'} <= preceding:
                reject('MISSING_ORDER_DEPENDENCY', name)
            preceding.add(name)
        try:
            expected_intent = validate_intent(intent)
            plan_intent = validate_intent(getattr(plan, 'intent', None))
        except (ValidationError, ValueError, PydanticSerializationError):
            reject('INTENT_PLAN_MISMATCH')
        else:
            if (expected_intent.needs_clarification or
                expected_intent.model_dump(warnings=False) != plan_intent.model_dump(warnings=False)):
                reject('INTENT_PLAN_MISMATCH')
        # Existing intent has no trusted order action/authorization field. Neither
        # ORDER spelling nor an ORDER task is permission to execute a purchase.
        if ('ORDER' in names or getattr(plan, 'need_order', None) is not False
            or getattr(plan, 'task_type', None) is not TaskType.RECOMMEND):
            reject('INTENT_PLAN_MISMATCH', 'ORDER' if 'ORDER' in names else None)
        if violations:
            return self._failure(violations)
        model = HomepageExecutionPlan if isinstance(plan, HomepageExecutionPlan) else ExecutionPlan
        try:
            validated = model.model_validate(plan.model_dump(warnings=False))
        except (ValidationError, PydanticSerializationError):
            reject('PLAN_SCHEMA_ERROR')
            return self._failure(violations)
        return ExecutionPlanGuardResult(success=True, validated_plan=ValidatedExecutionPlan(
            plan=validated, task_type='RECOMMEND', steps=tuple(names)))

    @staticmethod
    def _failure(violations):
        return ExecutionPlanGuardResult(success=False,
            error_code=violations[0].violation_code, violations=violations)
