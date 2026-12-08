"""Independent V2 execution entry. Not wired into HTTP or legacy Workflow."""
from langgraph.graph import END, START, StateGraph

from models.capability_execution_plan import ExecutionPlanV2
from services.workflow_capability_registry import WorkflowCapabilityRegistry
from .capability_graph_state import CapabilityExecutionContext
from .capability_node_factory import CapabilityNodeFactory


class CapabilityGraphExecutor:
    def __init__(self, registry: WorkflowCapabilityRegistry):
        self.snapshot = registry.freeze()
        self.factory = CapabilityNodeFactory(self.snapshot,
            {s.name: registry.get_binding(s.name) for s in self.snapshot.capabilities},
            schema_catalog=registry.schema_models())

    async def execute(self, plan: ExecutionPlanV2, *, context: CapabilityExecutionContext):
        plan = ExecutionPlanV2.model_validate(plan.model_dump(warnings=False), context={'snapshot': self.snapshot})
        initial = self.factory.validate_state({'registry_version': self.snapshot.registry_version,
            'manifest_hash': self.snapshot.manifest_hash, 'plan': plan, 'context': context})
        # Dict is transport ONLY: every node manually revalidates the full typed
        # State/Plan/output payload with this exact Registry validation context.
        graph = StateGraph(dict)
        previous = START
        for reference in plan.capabilities:
            name = reference.capability_name
            graph.add_node(name, self.factory.create_node(name))
            if previous == START:
                graph.add_edge(START, name)
            else:
                graph.add_conditional_edges(previous,
                    lambda state, next_name=name: END if state['error'] is not None else next_name,
                    [name, END])
            previous = name
        graph.add_edge(previous, END)
        result = self.factory.validate_state(await graph.compile().ainvoke(initial.model_dump()))
        if result.error is None:
            if result.completed_steps != tuple(r.step_name for r in plan.capabilities):
                raise ValueError('CAPABILITY_GRAPH_INCOMPLETE')
            result = self.factory.validate_state({**result.model_dump(), 'current_step': None})
        if result.plan != initial.plan or result.context != initial.context:
            raise ValueError('CAPABILITY_GRAPH_CONTEXT_CHANGED')
        return result
