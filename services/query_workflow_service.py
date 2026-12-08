"""Isolated runtime facade. All Agents/executor/providers are caller-injected.

No HTTP wiring, authenticated principal, persistent updates, retries or clients.
Homepage without a search message is context-driven and skips the Query Agent.
"""
from __future__ import annotations

from typing import Protocol

from langgraph.errors import NodeCancelledError
from pydantic import ValidationError

from models.planner_schema import ExecutionPlan, validate_intent
from models.query_intent_schema import NaturalLanguageRequest
from models.query_workflow_context import HomepageExecutionPlan
from models.workflow_execution_context import WorkflowExecutionContext
from models.workflow_request import WorkflowRequest
from models.workflow_response import WorkflowResponse
from models.schemas import AgentResult
from orchestrator.business_agent_nodes import BusinessAgentGraphState
from orchestrator.query_graph_state import QueryGraphState
from orchestrator.workflow_context_nodes import (
    ExperimentContextNode, ExperimentContextPort, ResponseContextNode, MemoryContextPort)
from orchestrator.workflow_lifecycle_nodes import (
    MemoryLoadNode, MemoryUpdateNode, PendingMemoryWriter, ResponseBuildNode)
from services.query_agent_adapter import AgentPort
from services.workflow_response_guard import WorkflowResponseGuard, ranked_candidate_scope
from services.execution_plan_guard import ExecutionPlanGuard


class GraphExecutorPort(Protocol):
    async def execute(self, plan: ExecutionPlan, *, context: WorkflowExecutionContext) -> QueryGraphState: ...


class WorkflowError(RuntimeError):
    """Explicit failure, never an empty successful response. Cause is retained."""
    success = False

    def __init__(self, code: str, *, stage: str, cause_code=None, clarification_question=None):
        self.code = self.error_code = code
        self.stage = stage
        self.cause_code = cause_code if (isinstance(cause_code,str) and len(cause_code) <= 128
            and cause_code.isascii() and all(c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ_0123456789' for c in cause_code)) else None
        self.clarification_question = clarification_question
        super().__init__(code)


def _result(result, name, stage):
    if (not isinstance(result, AgentResult) or result.agent_name != name
            or type(result.success) is not bool or type(result.degraded) is not bool):
        raise WorkflowError(f'WORKFLOW_{stage}_FAILED', stage=stage, cause_code='INVALID_AGENT_RESULT')
    if not result.success:
        raise WorkflowError(f'WORKFLOW_{stage}_FAILED', stage=stage, cause_code=result.error_code)
    return result


class QueryWorkflowService:
    def __init__(self, *, query_agent: AgentPort, planner_agent: AgentPort,
                 graph_executor: GraphExecutorPort, memory_reader: MemoryContextPort | None = None,
                 experiment_resolver: ExperimentContextPort | None = None,
                 memory_writer: PendingMemoryWriter | None = None,
                 enable_plan_guard: bool = True, enable_response_guard: bool = True,
                 execution_observer=None):
        if type(enable_plan_guard) is not bool or type(enable_response_guard) is not bool:
            raise ValueError('WORKFLOW_GUARD_FLAG_INVALID')
        if execution_observer is not None and not callable(getattr(execution_observer, 'record', None)):
            raise TypeError('WORKFLOW_OBSERVER_INVALID')
        self.enable_plan_guard, self.enable_response_guard = enable_plan_guard, enable_response_guard
        self.execution_observer = execution_observer
        # No defaults that silently instantiate real Agents or business clients.
        self.query_agent, self.planner_agent, self.graph_executor = query_agent, planner_agent, graph_executor
        self.memory_reader, self.experiment_resolver, self.memory_writer = (
            memory_reader, experiment_resolver, memory_writer)

    async def execute(self, request: WorkflowRequest) -> WorkflowResponse:
        if not isinstance(request, WorkflowRequest):
            raise WorkflowError('WORKFLOW_REQUEST_INVALID', stage='REQUEST')
        try:
            request = WorkflowRequest.model_validate(request.model_dump())
        except ValidationError as exc:
            raise WorkflowError('WORKFLOW_REQUEST_INVALID', stage='REQUEST') from exc
        context = WorkflowExecutionContext(scene=request.scene, top_k=request.top_k,
                                           request_source='isolated_workflow')
        homepage = request.scene == 'homepage' and request.message.strip() in {'', 'homepage'}
        query_result = None
        if not homepage:
            try:
                query_result = _result(await self.query_agent.run(
                    request=NaturalLanguageRequest(message=request.message)), 'user_query', 'QUERY')
                intent = validate_intent(query_result.data.get('intent'))
                if intent.raw_query != request.message or intent.effective_query != request.message:
                    raise WorkflowError('WORKFLOW_QUERY_FAILED', stage='QUERY', cause_code='QUERY_CHANGED')
                if intent.needs_clarification:
                    raise WorkflowError('WORKFLOW_NEEDS_CLARIFICATION', stage='QUERY',
                        cause_code='QUERY_NEEDS_CLARIFICATION', clarification_question=intent.clarification_question)
            except (WorkflowError, NodeCancelledError):
                raise
            except Exception as exc:
                raise WorkflowError('WORKFLOW_QUERY_FAILED', stage='QUERY', cause_code=getattr(exc,'code',None)) from exc
        try:
            arguments = {'context':context} if homepage else {'query_result':query_result}
            planned = _result(await self.planner_agent.run(**arguments), 'planner', 'PLAN')
            plan = planned.data.get('execution_plan')
            expected = HomepageExecutionPlan if homepage else ExecutionPlan
            if not isinstance(plan, expected) or (not homepage and isinstance(plan, HomepageExecutionPlan)):
                raise WorkflowError('WORKFLOW_PLAN_FAILED', stage='PLAN', cause_code='INVALID_PLAN_RESULT')
        except (WorkflowError, NodeCancelledError):
            raise
        except Exception as exc:
            raise WorkflowError('WORKFLOW_PLAN_FAILED', stage='PLAN', cause_code=getattr(exc,'code',None)) from exc
        # Admission happens before context resolution or any Graph/Agent node.
        # Unknown validator program exceptions propagate; no fallback/replanning.
        if self.enable_plan_guard:
            checked_plan = ExecutionPlanGuard().validate(plan, plan.intent if homepage else intent)
            if self.execution_observer is not None:
                self.execution_observer.record('PLAN_GUARD', checked_plan.success)
            if not checked_plan.success:
                error = WorkflowError('PLAN_VALIDATION_FAILED', stage='PLANNER', cause_code=checked_plan.error_code)
                error.plan_guard_result = checked_plan
                raise error
            plan = checked_plan.validated_plan.plan
        else:
            # DEMO opt-out never disables the original schema/intent boundary.
            plan = expected.model_validate(plan.model_dump(warnings=False))
            if not homepage and plan.intent.model_dump() != intent.model_dump():
                raise WorkflowError('WORKFLOW_PLAN_FAILED', stage='PLAN', cause_code='INTENT_CHANGED')
        try:
            prepared = BusinessAgentGraphState(intent=plan.intent, plan=plan, context=context, user_id=request.user_id)
            prepared = await MemoryLoadNode(self.memory_reader).execute(prepared)
            if (request.user_id is not None and prepared.user_profile is not None
                    and prepared.user_profile.user_id != request.user_id):
                raise WorkflowError('WORKFLOW_CONTEXT_FAILED', stage='CONTEXT', cause_code='MEMORY_USER_MISMATCH')
            prepared = await ExperimentContextNode(self.experiment_resolver).execute(prepared)
        except (WorkflowError, NodeCancelledError):
            raise
        except Exception as exc:
            raise WorkflowError('WORKFLOW_CONTEXT_FAILED', stage='CONTEXT', cause_code=getattr(exc,'code',None)) from exc
        try:
            with ranked_candidate_scope() as evidence:
                result = await self.graph_executor.execute(plan, context=prepared.context)
            if not isinstance(result, QueryGraphState):
                raise WorkflowError('WORKFLOW_GRAPH_FAILED', stage='GRAPH', cause_code='INVALID_GRAPH_RESULT')
            if result.error is not None:
                raise WorkflowError('WORKFLOW_GRAPH_FAILED', stage='GRAPH', cause_code=result.error)
            if (result.plan != plan or result.context != prepared.context
                    or result.user_id not in (None, request.user_id)):
                raise WorkflowError('WORKFLOW_GRAPH_FAILED', stage='GRAPH', cause_code='GRAPH_CONTEXT_CHANGED')
            # Existing executor initializes its own State. Carry ONLY the verified
            # pre-graph read metadata/identity hint, not arbitrary tool dictionaries.
            state = BusinessAgentGraphState.model_validate({**result.model_dump(),
                'user_id':request.user_id, 'memory_load_status':prepared.memory_load_status})
            if state.completed_steps != [step.step_name.value for step in plan.steps]:
                raise WorkflowError('WORKFLOW_GRAPH_FAILED', stage='GRAPH', cause_code='GRAPH_INCOMPLETE')
            # Catalog records original ranked ID/price evidence before later
            # Agents. Legacy injected mocks use their preserved graph candidates.
            candidates = evidence.candidates if evidence.candidates is not None else state.results['products']['products']
            guard = WorkflowResponseGuard(ranked_candidates=candidates, top_k=prepared.top_k or 10) if self.enable_response_guard else None
        except (WorkflowError, NodeCancelledError):
            raise
        except Exception as exc:
            raise WorkflowError('WORKFLOW_GRAPH_FAILED', stage='GRAPH', cause_code=getattr(exc,'code',None)) from exc
        try:
            state = await ResponseContextNode().execute(state)  # Placeholder only.
            state = await MemoryUpdateNode(self.memory_writer).execute(state)  # Proposal only.
            state = await ResponseBuildNode().execute(state)
            if state.response is None:
                raise WorkflowError('WORKFLOW_LIFECYCLE_FAILED', stage='LIFECYCLE', cause_code='RESPONSE_MISSING')
            if guard is None:
                return WorkflowResponse.model_validate(state.response.model_dump(warnings=False))
            checked = guard.validate(state.response)
            if self.execution_observer is not None:
                self.execution_observer.record('RESPONSE_GUARD', checked.success)
            if not checked.success:
                error = WorkflowError('WORKFLOW_RESPONSE_GUARD_FAILED', stage='RESPONSE', cause_code=checked.error_code)
                error.guard_result = checked
                raise error
            return checked.validated_response.response
        except (WorkflowError, NodeCancelledError):
            raise
        except Exception as exc:
            raise WorkflowError('WORKFLOW_LIFECYCLE_FAILED', stage='LIFECYCLE', cause_code=getattr(exc,'code',None)) from exc
