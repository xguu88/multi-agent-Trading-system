"""Isolated LangGraph executor: default mock or explicit injected Agent mode.

No production Supervisor wiring, concrete Agent construction or persistence.
"""
from __future__ import annotations

from typing import Any

from langgraph.errors import NodeCancelledError
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from models.planner_schema import ExecutionPlan, TaskType

from .query_graph_state import MOCK_OUTPUTS, QueryGraphState
from models.query_workflow_context import HomepageExecutionPlan, QueryWorkflowContext
from models.workflow_execution_context import validate_execution_context


class QueryGraphError(RuntimeError):
    """Stable boundary code; original execution exceptions are kept as __cause__."""
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


class QueryGraphExecutor:
    def __init__(self, *, product_agent=None, inventory_agent=None, marketing_agent=None,
                 mode: str | None = None):
        injected = any(agent is not None for agent in
                       (product_agent, inventory_agent, marketing_agent))
        self.mode = mode if mode is not None else ('agent' if injected else 'mock')
        if self.mode not in {'mock', 'agent', 'business'} or (self.mode == 'mock' and injected):
            raise ValueError('GRAPH_INVALID_MODE')
        self.agents = (product_agent, inventory_agent, marketing_agent)

    @staticmethod
    def _mock_step(state: QueryGraphState, step_name: str) -> dict[str, Any]:
        planned = [step.step_name.value for step in state.plan.steps]
        index = len(state.completed_steps)
        if index >= len(planned) or planned[index] != step_name:
            raise ValueError('GRAPH_STEP_OUT_OF_ORDER')
        key, marker = MOCK_OUTPUTS[step_name]
        payload = state.model_dump()
        payload.update(current_step=step_name,
                       completed_steps=[*state.completed_steps, step_name],
                       results={**state.results, key: marker})
        return QueryGraphState.model_validate(payload).model_dump()

    async def product_retrieval_node(self, state: QueryGraphState) -> dict[str, Any]:
        return self._mock_step(state, 'PRODUCT_RETRIEVAL')

    async def inventory_check_node(self, state: QueryGraphState) -> dict[str, Any]:
        return self._mock_step(state, 'INVENTORY_CHECK')

    async def marketing_generation_node(self, state: QueryGraphState) -> dict[str, Any]:
        return self._mock_step(state, 'MARKETING_GENERATION')

    @staticmethod
    def _validated_node(handler, step_name: str, expected_plan: dict):
        async def node(state: QueryGraphState):
            # LangGraph can otherwise ignore update keys outside its channels.
            # Explicit validation happens before returning an update to the graph.
            before = QueryGraphState.model_validate(state.model_dump())
            updates = await handler(before.model_copy(deep=True))
            if not isinstance(updates, dict):
                raise TypeError('GRAPH_NODE_UPDATE_MUST_BE_OBJECT')
            after = QueryGraphState.model_validate({**before.model_dump(), **updates})
            if after.plan.model_dump() != expected_plan:
                raise ValueError('GRAPH_NODE_CANNOT_CHANGE_PLAN')
            if after.completed_steps != [*before.completed_steps, step_name]:
                raise ValueError('GRAPH_NODE_MUST_COMPLETE_EXACTLY_ONE_STEP')
            if after.current_step != step_name or after.error is not None:
                raise ValueError('GRAPH_INVALID_NODE_COMPLETION')
            return after.model_dump()
        return node

    async def execute(self, plan: ExecutionPlan, *,
                      context: QueryWorkflowContext | None = None) -> QueryGraphState:
        if plan is None:
            raise QueryGraphError('PLAN_EMPTY')
        if not isinstance(plan, ExecutionPlan):
            raise QueryGraphError('PLAN_UNSUPPORTED')
        task = getattr(plan, 'task_type', None)
        # Current Planner schema does not create these tasks. Reject reserved,
        # constructed inputs without loosening it or publishing invalid State.
        if task is TaskType.ORDER:
            raise QueryGraphError('GRAPH_UNSUPPORTED_TASK')
        if task is TaskType.QUERY:
            raise QueryGraphError('GRAPH_QUERY_ONLY')
        if task is not TaskType.RECOMMEND:
            raise QueryGraphError('PLAN_UNSUPPORTED')
        if not getattr(plan, 'steps', None):
            raise QueryGraphError('PLAN_EMPTY')
        try:
            model = HomepageExecutionPlan if isinstance(plan, HomepageExecutionPlan) else ExecutionPlan
            validated = model.model_validate(plan.model_dump(warnings=False))
        except ValidationError as exc:
            raise QueryGraphError('PLAN_UNSUPPORTED') from exc
        expected_plan = validated.model_dump()
        # 'agent' remains the Stage 5.7-compatible name; both real-node modes
        # now route through explicit Business Nodes, never concrete imports.
        if self.mode in {'agent', 'business'}:
            return await self._execute_agents(validated, context)
        if isinstance(validated, HomepageExecutionPlan):
            raise QueryGraphError('GRAPH_HOMEPAGE_REQUIRES_AGENT_MODE')
        # Mock execution retains caller context too; it still emits markers only.
        if context is not None and not isinstance(context, QueryWorkflowContext):
            raise QueryGraphError('GRAPH_INVALID_CONTEXT')
        try:
            initial = QueryGraphState(intent=validated.intent, plan=validated,
                                      **({'context':context} if context is not None else {}))
        except ValidationError as exc:
            raise QueryGraphError('GRAPH_INVALID_CONTEXT') from exc
        handlers = {
            'PRODUCT_RETRIEVAL': ('product_retrieval', self.product_retrieval_node),
            'INVENTORY_CHECK': ('inventory_check', self.inventory_check_node),
            'MARKETING_GENERATION': ('marketing_generation', self.marketing_generation_node),
        }
        try:
            graph = StateGraph(QueryGraphState)
            previous = START
            # Only approved plan steps are wired. No conditional business routing,
            # checkpointer, shared state, execution loop or original Graph import.
            for step in validated.steps:
                name, handler = handlers[step.step_name.value]
                graph.add_node(name, self._validated_node(handler, step.step_name.value, expected_plan))
                graph.add_edge(previous, name)
                previous = name
            graph.add_edge(previous, END)
            result = await graph.compile().ainvoke(initial.model_dump())
            final = QueryGraphState.model_validate(result)
            if (final.completed_steps != [step.step_name.value for step in validated.steps]
                    or final.plan.model_dump() != expected_plan or final.error is not None):
                raise ValueError('GRAPH_INCOMPLETE_EXECUTION')
            # No node is executing after END; completed_steps retains the history.
            return QueryGraphState.model_validate({**final.model_dump(), 'current_step': None})
        except NodeCancelledError:
            # LangGraph wraps a node's cancellation in this framework exception;
            # preserve it and its CancelledError cause rather than reclassify it.
            raise
        except Exception as exc:
            # Never fabricate an empty state. Caller receives a stable code and
            # the original exception/traceback chain. Cancellation is not caught.
            raise QueryGraphError('GRAPH_EXECUTION_FAILED') from exc

    async def _execute_agents(self, plan, context):
        # Concrete Agents remain owned/injected by the caller.
        from .business_agent_nodes import (BusinessAgentGraphState, ProductRetrievalNode,
                                           InventoryCheckNode, MarketingGenerationNode)
        if context is None:
            context = QueryWorkflowContext(scene='homepage' if isinstance(plan, HomepageExecutionPlan) else 'search')
        if not isinstance(context, QueryWorkflowContext):
            raise QueryGraphError('GRAPH_INVALID_CONTEXT')
        try:
            context = validate_execution_context(context)
        except ValidationError as exc:
            raise QueryGraphError('GRAPH_INVALID_CONTEXT') from exc
        if isinstance(plan, HomepageExecutionPlan) and context.scene != 'homepage':
            raise QueryGraphError('GRAPH_HOMEPAGE_CONTEXT_MISMATCH')
        initial = BusinessAgentGraphState(intent=plan.intent, plan=plan, context=context)
        handlers = {'PRODUCT_RETRIEVAL': ProductRetrievalNode(self.agents[0]),
                    'INVENTORY_CHECK': InventoryCheckNode(self.agents[1]),
                    'MARKETING_GENERATION': MarketingGenerationNode(self.agents[2])}
        graph = StateGraph(BusinessAgentGraphState)
        previous = START
        names = [step.step_name.value for step in plan.steps]
        for name in names:
            graph.add_node(name, handlers[name])
            if previous == START:
                graph.add_edge(START, name)
            else:
                # Failed nodes terminate; they never invoke downstream Agents.
                graph.add_conditional_edges(previous,
                    lambda state, next_name=name: END if state.error else next_name,
                    [name, END])
            previous = name
        graph.add_edge(previous, END)
        try:
            output = await graph.compile().ainvoke(initial.model_dump())
            final = BusinessAgentGraphState.model_validate(output)
            if final.plan != plan or final.context != context:
                raise ValueError('GRAPH_PLAN_OR_CONTEXT_CHANGED')
            if final.error is None:
                if final.completed_steps != names:
                    raise ValueError('GRAPH_INCOMPLETE_EXECUTION')
                final = BusinessAgentGraphState.model_validate({**final.model_dump(), 'current_step': None})
            return final
        except NodeCancelledError:
            raise
        except Exception as exc:
            raise QueryGraphError('GRAPH_EXECUTION_FAILED') from exc
