"""Isolated Intent -> Plan boundary. It does not run any plan steps."""
from __future__ import annotations

from traceback import extract_tb

from pydantic import ValidationError

from models.planner_schema import ExecutionPlan, validate_intent
from models.schemas import AgentResult
from models.query_workflow_context import QueryWorkflowContext, HomepageExecutionPlan
from models.workflow_execution_context import validate_execution_context
from services.query_planner import PlannerError, QueryPlanner

from .base_agent import BaseAgent, logger


class PlanBoundaryError(ValueError):
    def __init__(self, code: str, error_type: str):
        self.code, self.error_type = code, error_type
        super().__init__(code)


class PlannerAgent(BaseAgent):
    def __init__(self, planner: QueryPlanner | None = None):
        super().__init__(name='planner', max_retries=1)
        self.planner = planner if planner is not None else QueryPlanner()

    async def _execute(self, **kwargs) -> AgentResult:
        if set(kwargs) == {'context'}:
            return self._homepage_plan(kwargs['context'])
        if set(kwargs) == {'intent'}:
            candidate = kwargs['intent']
        elif set(kwargs) == {'query_result'}:
            result = kwargs['query_result']
            if (not isinstance(result, AgentResult) or not result.success
                    or result.agent_name != 'user_query'):
                raise PlanBoundaryError('PLAN_INVALID_INTENT', 'InvalidQueryResult')
            candidate = result.data.get('intent')
        else:
            raise PlanBoundaryError('PLAN_INVALID_INTENT', 'InvalidAgentArguments')
        try:
            value = validate_intent(candidate)
        except (ValidationError, ValueError) as exc:
            raise PlanBoundaryError('PLAN_INVALID_INTENT', type(exc).__name__) from exc
        # Clarification is rejected even if an injected planner ignores the flag.
        if value.needs_clarification:
            raise PlanBoundaryError('PLAN_NEEDS_CLARIFICATION', 'ClarificationRequired')
        expected_intent = value.model_dump()
        try:
            plan = self.planner.plan(value)
        except PlannerError as exc:
            code = {'PLANNER_NEEDS_CLARIFICATION': 'PLAN_NEEDS_CLARIFICATION',
                    'PLAN_INVALID_INTENT': 'PLAN_INVALID_INTENT'}.get(exc.code)
            if code is None:
                raise
            raise PlanBoundaryError(code, type(exc).__name__) from exc
        except ValidationError as exc:
            raise PlanBoundaryError('PLAN_GENERATION_FAILED', 'ValidationError') from exc
        if not isinstance(plan, ExecutionPlan):
            raise PlanBoundaryError('PLAN_GENERATION_FAILED', 'InvalidPlannerResult')
        try:
            plan = ExecutionPlan.model_validate(plan.model_dump(warnings=False))
        except ValidationError as exc:
            raise PlanBoundaryError('PLAN_GENERATION_FAILED', 'ValidationError') from exc
        if plan.intent.model_dump() != expected_intent:
            raise PlanBoundaryError('PLAN_GENERATION_FAILED', 'IntentIdentityMismatch')
        return AgentResult(agent_name=self.name, success=True, confidence=plan.confidence,
                           data={'execution_plan': plan})

    def _homepage_plan(self, context) -> AgentResult:
        if not isinstance(context, QueryWorkflowContext):
            raise PlanBoundaryError('PLAN_INVALID_INTENT', 'InvalidHomepageContext')
        try:
            context = validate_execution_context(context)
        except ValidationError as exc:
            raise PlanBoundaryError('PLAN_INVALID_INTENT', 'ValidationError') from exc
        if context.scene != 'homepage':
            raise PlanBoundaryError('PLAN_INVALID_INTENT', 'InvalidHomepageScene')
        try:
            plan = self.planner.plan(context=context)
            if not isinstance(plan, HomepageExecutionPlan):
                raise PlanBoundaryError('PLAN_GENERATION_FAILED', 'InvalidHomepagePlan')
            plan = HomepageExecutionPlan.model_validate(plan.model_dump())
        except (ValidationError, PlannerError) as exc:
            raise PlanBoundaryError('PLAN_GENERATION_FAILED', type(exc).__name__) from exc
        return AgentResult(agent_name=self.name, success=True, confidence=plan.confidence,
                           data={'execution_plan':plan})

    def _fallback(self, latency_ms: float, exc: Exception) -> AgentResult:
        # Unknown program errors/cancellation are not swallowed as an empty plan.
        if not isinstance(exc, PlanBoundaryError):
            raise exc
        cause = exc.__cause__ if exc.__cause__ is not None else exc
        frames = [{'file': f.filename.replace('\\', '/').rsplit('/', 1)[-1],
                   'function': f.name, 'line': f.lineno}
                  for f in extract_tb(cause.__traceback__)[-8:]]
        logger.error('planner.boundary_failed', error_code=exc.code,
                     error_type=exc.error_type, frames=frames)
        messages = {'PLAN_INVALID_INTENT': 'Intent is invalid or has no planning target',
                    'PLAN_NEEDS_CLARIFICATION': 'Intent requires clarification before planning',
                    'PLAN_GENERATION_FAILED': 'Planner output is invalid'}
        return AgentResult(agent_name=self.name, success=False, latency_ms=latency_ms,
            confidence=0.0, degraded=exc.code != 'PLAN_NEEDS_CLARIFICATION',
            error_code=exc.code, error=messages[exc.code], data={'error_type': exc.error_type})
