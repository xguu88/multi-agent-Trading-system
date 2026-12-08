"""Project existing public Trace/Response to evidence without inventing details."""
from models.workflow_trace import WorkflowTrace
from models.workflow_response import WorkflowResponse
from .evaluation_case import ExecutionEvidence


def from_trace(case_id,trace:WorkflowTrace):
    trace=WorkflowTrace.model_validate(trace.model_dump(exclude_unset=True))
    if trace.status not in {'success','failure','clarification'}:
        raise ValueError('TRACE_NOT_TERMINAL')
    fields=trace.model_fields_set
    detailed=trace.observation_scope=='agent_boundaries_and_graph_completion'
    business={'PRODUCT_RETRIEVAL','INVENTORY_CHECK','MARKETING_GENERATION'}
    nodes=[node for node in trace.node_status if node.node in business]
    attempted=any(node.status in {'START','SUCCESS','FAILED'} for node in nodes)
    known_absence=len(nodes)==3 and all(node.status=='NOT_RUN' for node in nodes)
    execution=attempted if attempted or known_absence else None
    return ExecutionEvidence(case_id=case_id,source='saved_offline',status=trace.status,
        plan_steps=[step.value for step in trace.plan_steps] if detailed and 'plan_steps' in fields else None,
        executed_business=execution if detailed else None,
        latency_ms=trace.latency_ms if 'latency_ms' in fields else None)


def from_response(case_id,response:WorkflowResponse, *, candidate_prices=None):
    response=WorkflowResponse.model_validate(response.model_dump())
    return ExecutionEvidence(case_id=case_id,source='saved_offline',status='success',
        response=response,candidate_prices=candidate_prices)
    # A valid Response is not proof of tool/Guard execution, Intent or tokens.
