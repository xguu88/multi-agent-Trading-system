"""HTTP-to-runtime adapter; no Agent/Graph/database creation or business rules."""
from typing import Protocol

from models.workflow_api_schema import WorkflowChatRequest, WorkflowChatResponse, PublicWorkflowResponse
from models.workflow_request import WorkflowRequest
from models.workflow_response import WorkflowResponse
from services.query_workflow_service import QueryWorkflowService, WorkflowError
from services.workflow_trace_collector import WorkflowTraceCollector


class WorkflowServicePort(Protocol):
    async def execute(self, request: WorkflowRequest) -> WorkflowResponse: ...


class WorkflowAPIService:
    def __init__(self, workflow: WorkflowServicePort, *, trace_collector: WorkflowTraceCollector | None = None):
        if not callable(getattr(workflow, 'execute', None)):
            raise TypeError('WORKFLOW_API_EXECUTOR_REQUIRED')
        # This unauthenticated isolated demo must not expose a private memory or
        # experiment runtime. Fake ports are trusted test/composition dependencies.
        if isinstance(workflow, QueryWorkflowService) and any(value is not None for value in
                (workflow.memory_reader, workflow.memory_writer, workflow.experiment_resolver)):
            raise ValueError('WORKFLOW_API_PRIVATE_CONTEXT_UNSUPPORTED')
        self.trace_collector = trace_collector if trace_collector is not None else WorkflowTraceCollector()
        self.workflow, self._trace_scope = self.trace_collector.instrument(workflow)

    async def chat(self, request: WorkflowChatRequest) -> WorkflowChatResponse:
        with self.trace_collector.capture(scope=self._trace_scope) as capture:
            capture.node('WORKFLOW', 'START')
            result = await self._chat(request)
            stage = {'QUERY_ERROR':'QUERY', 'PLANNER_ERROR':'PLANNER',
                     'AGENT_ERROR':'AGENT', 'WORKFLOW_ERROR':'WORKFLOW'}.get(result.error_code)
            capture.finish(result.status, stage)
            return WorkflowChatResponse.model_validate({**result.model_dump(), 'trace':capture.snapshot()})

    async def _chat(self, request: WorkflowChatRequest) -> WorkflowChatResponse:
        if not isinstance(request, WorkflowChatRequest):
            raise TypeError('WORKFLOW_API_TYPED_REQUEST_REQUIRED')
        request = WorkflowChatRequest.model_validate(request.model_dump())
        # user_id is only a demo label, NOT authenticated identity. Never pass it
        # into memory/experiment resolution or claim user-specific personalization.
        internal = WorkflowRequest(message=request.query, scene='search', user_id=None)
        try:
            output = await self.workflow.execute(internal)
        except WorkflowError as exc:
            if exc.code == 'WORKFLOW_NEEDS_CLARIFICATION':
                question = exc.clarification_question
                if isinstance(question, str) and question.strip() and len(question) <= 256:
                    return WorkflowChatResponse(success=False, status='clarification', error_code='QUERY_ERROR',
                        needs_clarification=True, clarification_question=question)
                return WorkflowChatResponse(success=False, status='failure', error_code='WORKFLOW_ERROR')
            code = ('QUERY_ERROR' if exc.stage in {'QUERY', 'REQUEST'} else
                    'PLANNER_ERROR' if exc.stage in {'PLAN', 'PLANNER'} else
                    'AGENT_ERROR' if exc.cause_code in {
                        'PRODUCT_AGENT_FAILED', 'INVENTORY_AGENT_FAILED', 'MARKETING_AGENT_FAILED'} else
                    'WORKFLOW_ERROR')
            return WorkflowChatResponse(success=False, status='failure', error_code=code)
        # Unknown program exceptions/invalid upstream contracts propagate to 500,
        # not a fabricated empty successful recommendation or a broad fallback.
        if not isinstance(output, WorkflowResponse):
            raise TypeError('WORKFLOW_API_INVALID_RUNTIME_RESPONSE')
        output = WorkflowResponse.model_validate(output.model_dump())
        public = PublicWorkflowResponse(products=output.products, marketing=output.marketing,
            inventory_status=output.inventory_status, strategy=output.strategy)
        # Current execute() provides no intent/plan trace. Leave optional fields
        # null instead of re-running Query/Planner or synthesizing a plan.
        return WorkflowChatResponse(success=True, status='success', response=public)
