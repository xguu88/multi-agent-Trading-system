"""Step12 pure admission; no Agent, runtime execution, Memory or I/O."""
from pydantic import ValidationError
from models.capability_execution_plan import ExecutionPlanV2
from models.llm_plan_schema import (LLMPlanGuardResult, LLMPlanViolation, PlanAdmissionMetadata,
    parse_llm_plan)
from models.planner_schema import ExecutionPlan, ExecutionStep, StepName, TaskType, validate_intent
from models.workflow_capability_schema import RegistrySnapshot
from services.execution_plan_guard import ExecutionPlanGuard
from services.planner_client import planner_intent_hash


def schema_error_code(exc):
    for error in exc.errors(include_input=False, include_context=False):
        for code in ('PLANNER_FORBIDDEN_CAPABILITY', 'PLANNER_UNKNOWN_CAPABILITY', 'PLANNER_SNAPSHOT_REQUIRED'):
            if error['msg'] == 'Value error, '+code: return code
    return 'PLANNER_SCHEMA_INVALID'


def admit_llm_plan(proposal, intent, snapshot):
    def deny(code, step=None, *, clarify=False):
        return LLMPlanGuardResult(success=False, error_code=code,
            violations=(LLMPlanViolation(code=code, step=step),), needs_clarification=clarify)
    try:
        intent = validate_intent(intent)
        if not isinstance(snapshot, RegistrySnapshot): return deny('PLANNER_SNAPSHOT_REQUIRED')
        snapshot = RegistrySnapshot.model_validate(snapshot.model_dump())
    except (ValidationError, ValueError): return deny('PLANNER_INVALID_ARGUMENT')
    try:
        value = parse_llm_plan(proposal, snapshot)
    except ValidationError as exc: return deny(schema_error_code(exc))
    except (TypeError, ValueError): return deny('PLANNER_SCHEMA_INVALID')
    if intent.needs_clarification or value.task_type == 'clarification':
        if value.steps: return deny('PLANNER_INTENT_MISMATCH')
        return deny('PLANNER_NEEDS_CLARIFICATION', clarify=True)
    if value.task_type != 'recommend' or not (intent.categories or intent.positive_features):
        return deny('PLANNER_INTENT_MISMATCH')
    if not value.steps: return deny('PLANNER_EMPTY_PLAN')
    specs = {s.name: s for s in snapshot.capabilities}
    names = tuple(s.capability for s in value.steps)
    produced, seen = set(), set()
    for name in names:
        spec = specs[name]
        if name in seen or spec.result_key in produced: return deny('PLANNER_DUPLICATE_CAPABILITY', name)
        if not set(spec.required_results) <= produced: return deny('PLANNER_MISSING_DEPENDENCY', name)
        if 'recommend_http_v1' not in spec.compatible_profiles: return deny('PLANNER_UNSUPPORTED_PROFILE', name)
        seen.add(name); produced.add(spec.result_key)
    if not {'products', 'inventory', 'marketing'} <= produced: return deny('PLANNER_MISSING_DEPENDENCY')
    # A projection for the existing V1 Guard, NOT another planning call. Unknown
    # future steps fail closed until their admission profile is explicitly added.
    try:
        projected = ExecutionPlan(intent=intent, task_type=TaskType.RECOMMEND,
            steps=[ExecutionStep(step_name=StepName(specs[n].step_name)) for n in names],
            need_inventory=True, need_marketing=True, need_order=False, confidence=intent.confidence)
    except (ValidationError, ValueError): return deny('PLANNER_UNSUPPORTED_PROFILE')
    admission = ExecutionPlanGuard().validate(projected, intent)
    if not admission.success: return deny('PLANNER_EXECUTION_PLAN_REJECTED')
    try:
        plan = ExecutionPlanV2.from_snapshot(snapshot, names)
    except (ValidationError, ValueError): return deny('PLANNER_CAPABILITY_PLAN_REJECTED')
    metadata = PlanAdmissionMetadata(registry_version=snapshot.registry_version,
        manifest_hash=snapshot.manifest_hash, intent_hash=planner_intent_hash(intent),
        checks=('REGISTRY', 'DEPENDENCY', 'EXECUTION_PLAN_GUARD', 'CAPABILITY_V2'))
    return LLMPlanGuardResult.model_validate(dict(success=True, validated_plan=plan, metadata=metadata),
        context={'snapshot': snapshot})
