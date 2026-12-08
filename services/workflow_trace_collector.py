"""Request-local observation over existing ports; no retries or side effects.

No query, prompt, memory, Agent.data, exception text or credentials are retained.
Graph business node statuses come from completed/failing State evidence, NOT
invented starts or individual timing. Unknown exceptions still propagate.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from math import isfinite
from time import perf_counter

from models.planner_schema import ExecutionPlan, ExecutionStep, StepName
from models.query_intent_schema import ValidatedUserIntent
from models.schemas import AgentResult
from models.workflow_trace import IntentTraceSummary, WorkflowTrace, WorkflowTraceNode
from orchestrator.query_graph_state import QueryGraphState
from services.query_workflow_service import QueryWorkflowService

STEP_NAMES = {'PRODUCT_RETRIEVAL', 'INVENTORY_CHECK', 'MARKETING_GENERATION'}
FAILED_STEPS = {'PRODUCT_AGENT_FAILED':'PRODUCT_RETRIEVAL',
                'INVENTORY_AGENT_FAILED':'INVENTORY_CHECK', 'MARKETING_AGENT_FAILED':'MARKETING_GENERATION'}


class TraceCapture:
    def __init__(self, clock, scope):
        self.clock, self.start = clock, clock()
        self.request_id = WorkflowTrace().request_id
        self.scope, self.status, self.error_stage = scope, 'running', None
        self.summary, self.steps, self.nodes, self.elapsed = None, [], {}, None

    def node(self, name, status):
        if name in {'WORKFLOW', 'QUERY', 'PLANNER', 'GRAPH', *STEP_NAMES}:
            self.nodes[name] = status

    def agent_result(self, stage, result):
        valid = isinstance(result, AgentResult) and result.success is True
        self.node(stage, 'SUCCESS' if valid else 'FAILED')
        if not valid:
            return
        if stage == 'QUERY':
            intent = result.data.get('intent') if isinstance(result.data, dict) else None
            if not isinstance(intent, ValidatedUserIntent):
                return
            # Shape-only safe projection. Never re-run validation/parser or read
            # raw_query/effective_query/feature strings/brand names/price values.
            fields = ('categories','brands','excluded_brands','positive_features','negative_features')
            values = [getattr(intent, field, None) for field in fields]
            if (any(not isinstance(v, list) or len(v) > 16 for v in values)
                    or type(intent.needs_clarification) is not bool):
                return
            self.summary = IntentTraceSummary(**dict(zip((f + '_count' for f in fields), map(len, values))),
                has_price_min=intent.price_min is not None, has_price_max=intent.price_max is not None,
                has_occasion=intent.occasion is not None, needs_clarification=intent.needs_clarification,
                source=getattr(intent, 'source', None) if getattr(intent, 'source', None) in ('RULE','LLM','HYBRID') else None)
            if intent.needs_clarification:
                self.node(stage, 'CLARIFICATION')
        elif stage == 'PLANNER':
            plan = result.data.get('execution_plan') if isinstance(result.data, dict) else None
            self.plan(plan)

    def plan(self, plan):
        if (isinstance(plan, ExecutionPlan) and isinstance(getattr(plan, 'steps', None), list) and len(plan.steps) <= 4
                and all(isinstance(s, ExecutionStep) and isinstance(s.step_name, StepName) for s in plan.steps)):
            self.steps = [s.step_name for s in plan.steps]
            for step in self.steps:
                if step.value in STEP_NAMES:
                    self.nodes.setdefault(step.value, 'NOT_RUN')

    def graph_result(self, state):
        if not isinstance(state, QueryGraphState):
            self.node('GRAPH', 'FAILED')
            return
        planned = {step.value for step in self.steps}
        completed = state.completed_steps if isinstance(state.completed_steps, list) else []
        for step in completed:
            if isinstance(step, str) and step in STEP_NAMES and step in planned:
                self.node(step, 'SUCCESS')
        if state.error is not None:
            failed = FAILED_STEPS.get(state.error) if isinstance(state.error, str) else None
            current = state.current_step
            if isinstance(current, str) and current in STEP_NAMES and current in planned:
                failed = current
            if failed in planned:
                self.node(failed, 'FAILED')
            self.node('GRAPH', 'FAILED')
        else:
            self.node('GRAPH', 'SUCCESS')

    def graph_failed_without_state(self):
        # A framework exception may occur AFTER some business calls. Without a
        # returned State, NOT_RUN would falsely assert they never executed.
        for name in STEP_NAMES:
            if self.nodes.get(name) == 'NOT_RUN':
                self.node(name, 'UNKNOWN')
        self.node('GRAPH', 'FAILED')

    def finish(self, status, error_stage=None):
        if self.elapsed is not None:
            return
        elapsed = (self.clock() - self.start) * 1000
        self.elapsed = elapsed if isfinite(elapsed) and elapsed >= 0 else 0.
        self.status, self.error_stage = status, error_stage
        # A successful Agent return is not proof that the Workflow subsequently
        # accepted its payload. Do not publish rejected intent/plan metadata.
        if status == 'failure' and error_stage == 'QUERY':
            self.summary = None
        if status == 'failure' and error_stage == 'PLANNER':
            self.steps = []
            for name in STEP_NAMES:
                self.nodes.pop(name, None)
        if status == 'failure' and error_stage in {'QUERY', 'PLANNER'} and error_stage in self.nodes:
            self.node(error_stage, 'FAILED')
        if 'WORKFLOW' in self.nodes:
            self.node('WORKFLOW', 'SUCCESS' if status == 'success' else
                      'CLARIFICATION' if status == 'clarification' else 'FAILED')

    def snapshot(self):
        elapsed = self.elapsed
        if elapsed is None:
            elapsed = max(0., (self.clock() - self.start) * 1000)
            if not isfinite(elapsed): elapsed = 0.
        return WorkflowTrace(request_id=self.request_id, intent_summary=self.summary,
            plan_steps=list(self.steps), node_status=[WorkflowTraceNode(node=k, status=v) for k,v in self.nodes.items()],
            latency_ms=elapsed, error_stage=self.error_stage, status=self.status, observation_scope=self.scope)


class _ObservedAgentPort:
    def __init__(self, port, stage, collector):
        self.port, self.stage, self.collector = port, stage, collector

    async def run(self, **kwargs):
        capture = self.collector.active()
        if capture: capture.node(self.stage, 'START')
        try:
            result = await self.port.run(**kwargs)
        except BaseException:
            if capture: capture.node(self.stage, 'FAILED')
            raise  # Includes cancellation; never convert it into empty success.
        if capture: capture.agent_result(self.stage, result)
        return result  # Same object; never mutate an Agent result or arguments.


class _ObservedGraphPort:
    def __init__(self, port, collector):
        self.port, self.collector = port, collector

    async def execute(self, plan, *, context):
        capture = self.collector.active()
        if capture:
            capture.plan(plan)
            capture.node('GRAPH', 'START')
        try:
            result = await self.port.execute(plan, context=context)
        except BaseException:
            if capture: capture.graph_failed_without_state()
            raise
        if capture: capture.graph_result(result)
        return result


class WorkflowTraceCollector:
    def __init__(self, *, clock=perf_counter):
        self.clock = clock
        self._capture = ContextVar('isolated_workflow_trace', default=None)

    def active(self):
        return self._capture.get()

    @contextmanager
    def capture(self, *, scope='workflow_boundary'):
        capture = TraceCapture(self.clock, scope)
        token = self._capture.set(capture)
        try:
            yield capture
        except BaseException:
            capture.finish('failure', 'WORKFLOW')
            raise
        finally:
            if capture.elapsed is None:
                capture.finish('failure', 'WORKFLOW')
            self._capture.reset(token)

    def instrument(self, workflow):
        if not isinstance(workflow, QueryWorkflowService):
            return workflow, 'workflow_boundary'  # No fictional inner nodes.
        # New facade over SAME injected objects; no Agent/Graph construction,
        # mutation, retries or production topology changes. Lifecycle stays in
        # the existing QueryWorkflowService, with the original dependencies.
        return QueryWorkflowService(
            query_agent=_ObservedAgentPort(workflow.query_agent, 'QUERY', self),
            planner_agent=_ObservedAgentPort(workflow.planner_agent, 'PLANNER', self),
            graph_executor=_ObservedGraphPort(workflow.graph_executor, self),
            memory_reader=workflow.memory_reader, experiment_resolver=workflow.experiment_resolver,
            memory_writer=workflow.memory_writer, enable_plan_guard=workflow.enable_plan_guard,
            enable_response_guard=workflow.enable_response_guard,
            execution_observer=workflow.execution_observer), 'agent_boundaries_and_graph_completion'
