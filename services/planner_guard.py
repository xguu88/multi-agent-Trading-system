"""Pure server policy and V2 building. Never executes bindings or reads reasoning."""
import hashlib
import json
from copy import deepcopy
from pydantic import ValidationError
from models.capability_execution_plan import ExecutionPlanV2
from models.llm_planner_schema import (
    PlannerGuardResult, PlannerProposal, PlannerValidationError, PlannerViolation, ValidatedPlanProposal,
)
from models.query_intent_schema import ValidatedUserIntent
from models.workflow_capability_schema import RegistrySnapshot

SUPPORTED_STEPS = frozenset({'PRODUCT_RETRIEVAL', 'INVENTORY_CHECK', 'MARKETING_GENERATION'})
FORBIDDEN_STEPS = frozenset({'ORDER', 'ORDER_CREATE', 'PAYMENT', 'REFUND', 'DELETE'})


def _failure(violations, *, clarification=False):
    return PlannerGuardResult(success=False, validated_plan_proposal=None, violations=violations[:32],
        error_code='PLANNER_NEEDS_CLARIFICATION' if clarification else 'PLANNER_GUARD_FAILED',
        needs_clarification=clarification)


def _v(code, step=None):
    return PlannerViolation(code=code, step=step)


class PlannerGuard:
    def validate_llm_plan(self, proposal, intent, snapshot):
        """Step12 opt-in proposal contract; legacy validate/build unchanged."""
        from services.llm_plan_admission import admit_llm_plan
        return admit_llm_plan(proposal, intent, snapshot)

    def validate(self, proposal: PlannerProposal, intent: ValidatedUserIntent,
                 snapshot: RegistrySnapshot) -> PlannerGuardResult:
        try:
            if isinstance(proposal, PlannerProposal) and (
                    set(proposal.__dict__) - set(PlannerProposal.model_fields) or proposal.model_extra):
                return _failure([_v('INVALID_PROPOSAL_SCHEMA')])
            value = PlannerProposal.model_validate(deepcopy(proposal.model_dump(warnings=False)
                if isinstance(proposal, PlannerProposal) else proposal))
        except ValidationError as exc:
            too_long = any(e['type'] == 'too_long' and e['loc'] and e['loc'][0] in
                ('required_capabilities', 'optional_capabilities') for e in exc.errors(include_input=False))
            return _failure([_v('PLAN_TOO_COMPLEX' if too_long else 'INVALID_PROPOSAL_SCHEMA')])
        try:
            if not isinstance(intent, ValidatedUserIntent):
                return _failure([_v('INVALID_INTENT')])
            checked_intent = ValidatedUserIntent.model_validate(intent.model_dump(warnings=False))
        except ValidationError:
            return _failure([_v('INVALID_INTENT')])
        try:
            if not isinstance(snapshot, RegistrySnapshot):
                return _failure([_v('INVALID_REGISTRY')])
            registry = RegistrySnapshot.model_validate(snapshot.model_dump(warnings=False))
        except ValidationError:
            return _failure([_v('INVALID_REGISTRY')])
        names = value.required_capabilities + value.optional_capabilities
        if (value.need_clarification != (value.task_type == 'clarification')
                or value.need_clarification and (not value.clarification_reason
                    or not value.clarification_reason.strip() or names)
                or not value.need_clarification and value.clarification_reason is not None):
            return _failure([_v('INVALID_CLARIFICATION_STATE')])
        if value.task_type == 'clarification':
            return _failure([_v('NEEDS_CLARIFICATION')], clarification=True)
        violations = []
        if value.task_type != 'recommend' or checked_intent.needs_clarification or not (
                checked_intent.categories or checked_intent.positive_features):
            violations.append(_v('INTENT_PLAN_MISMATCH'))
        if len(names) > 10:
            violations.append(_v('PLAN_TOO_COMPLEX'))
        if len(set(names)) != len(names):
            violations.append(_v('DUPLICATE_CAPABILITY'))
        specs = {spec.step_name: spec for spec in registry.capabilities}
        for name in dict.fromkeys(names):
            spec = specs.get(name)
            if name not in SUPPORTED_STEPS or spec is None:
                violations.append(_v('UNKNOWN_CAPABILITY', name))
            if name in FORBIDDEN_STEPS or spec is not None and spec.side_effect_class == 'BUSINESS_WRITE':
                violations.append(_v('INTENT_PLAN_MISMATCH', name))
        if not SUPPORTED_STEPS <= set(value.required_capabilities):
            violations.append(_v('MISSING_REQUIRED_CAPABILITY'))
        # Optional proposals are not promoted, silently ignored or read from prose.
        # V1's complete recommend profile already requires all three supported steps.
        if value.optional_capabilities:
            violations.append(_v('UNSUPPORTED_OPTIONAL_CAPABILITY'))
        produced = set()
        for name in value.required_capabilities:
            spec = specs.get(name)
            if spec is None:
                continue
            if not set(spec.required_results) <= produced:
                violations.append(_v('INVALID_DEPENDENCY_ORDER', name))
            if 'recommend_http_v1' not in spec.compatible_profiles:
                violations.append(_v('INTENT_PLAN_MISMATCH', name))
            produced.add(spec.result_key)
        if not {'products', 'inventory', 'marketing'} <= produced:
            violations.append(_v('MISSING_REQUIRED_CAPABILITY'))
        unique = list(dict.fromkeys((v.code, v.step) for v in violations))
        if unique:
            return _failure([_v(code, step) for code, step in unique])
        fingerprint = hashlib.sha256(json.dumps(checked_intent.model_dump(), sort_keys=True,
            ensure_ascii=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        admitted = ValidatedPlanProposal(proposal_id=value.proposal_id, registry_version=registry.registry_version,
            manifest_hash=registry.manifest_hash, intent_fingerprint=fingerprint,
            capability_names=tuple(specs[name].name for name in value.required_capabilities))
        return PlannerGuardResult(success=True, validated_plan_proposal=admitted, violations=[], error_code=None)


class PlanBuilder:
    """Re-admit originals against the CURRENT snapshot; no trusted JSON receipt."""
    def build(self, proposal: PlannerProposal, intent: ValidatedUserIntent,
              snapshot: RegistrySnapshot) -> ExecutionPlanV2:
        result = PlannerGuard().validate(proposal, intent, snapshot)
        if not result.success:
            raise PlannerValidationError(result)
        # from_snapshot owns final reference, version, dependency/profile checks.
        return ExecutionPlanV2.from_snapshot(snapshot, result.validated_plan_proposal.capability_names)
# Step9 admission is an explicit separate API; Step5 Guard/Builder above retain
# their existing proposal format and error codes.
from dataclasses import dataclass

from models.planner_schema import PlannerProposal as StepPlannerProposal, validate_intent
from models.query_workflow_context import QueryWorkflowContext


@dataclass(frozen=True)
class StepPlannerGuardResult:
    success: bool
    execution_plan: ExecutionPlanV2 | None = None
    error_code: str | None = None
    stage: str = 'PLANNER'
    cause_code: str | None = None
    needs_clarification: bool = False


# These references assert the existing legacy Binding semantics. No literal
# argument is discarded, no new runtime argument channel is introduced.
_INPUT_REFERENCES = {
    ('product_input', 1): {'query': 'intent.effective_query', 'num_items': 'context.top_k',
                         'user_profile': 'context.user_profile', 'strategy': 'context.strategy'},
    ('inventory_input', 1): {'products': 'results.products'},
    ('marketing_input', 1): {'products': 'results.inventory.available_products',
                           'user_profile': 'context.user_profile'},
}


def planner_input_references(schema_ref):
    """Read-only copy of supported Binding assertions, not executable arguments."""
    value = _INPUT_REFERENCES.get((schema_ref.id, schema_ref.version))
    return dict(value) if value is not None else None


class StepPlannerGuard:
    """Read-only proposal admission. Never calls a Binding, Agent or Executor."""
    def __init__(self, *, schema_catalog=None):
        if schema_catalog is None:
            from services.workflow_capability_definitions import DEFAULT_SCHEMA_CATALOG
            schema_catalog = DEFAULT_SCHEMA_CATALOG
        self.schema_catalog = dict(schema_catalog)

    @staticmethod
    def _deny(code, *, clarification=False):
        return StepPlannerGuardResult(False, error_code=code, cause_code=code,
                                      needs_clarification=clarification)

    def validate_generation(self, generation, intent, snapshot, *, context=None):
        """Pin the asynchronous proposal to its original intent and manifest."""
        from services.planner_client import PlannerGeneration, planner_intent_hash
        if not isinstance(generation, PlannerGeneration):
            return self._deny('INVALID_ARGUMENT')
        if ((generation.registry_version, generation.manifest_hash) !=
                (snapshot.registry_version, snapshot.manifest_hash)
                or generation.intent_hash != planner_intent_hash(intent)):
            return self._deny('INVALID_ARGUMENT')
        return self.validate(generation.proposal, intent, snapshot, context=context)

    def validate(self, proposal, intent, snapshot, *, context=None):
        try:
            value = StepPlannerProposal.model_validate(
                proposal.model_dump() if isinstance(proposal, StepPlannerProposal) else proposal)
        except ValidationError:
            return self._deny('PLAN_SCHEMA_INVALID')
        try:
            intent = validate_intent(intent)
            snapshot = RegistrySnapshot.model_validate(snapshot.model_dump())
            context = (QueryWorkflowContext() if context is None else
                       QueryWorkflowContext.model_validate(context.model_dump()))
        except (ValidationError, ValueError):
            return self._deny('INVALID_ARGUMENT')
        specs = {s.name: s for s in snapshot.capabilities}
        names = [s.capability_name for s in value.steps]
        for name in names:
            spec = specs.get(name)
            if (name in {'order', 'order_create', 'payment', 'inventory_write'} or
                spec is not None and (spec.side_effect_class == 'BUSINESS_WRITE'
                                      or spec.step_name in {'ORDER', 'ORDER_CREATE'})):
                return self._deny('FORBIDDEN_CAPABILITY')
            if spec is None:
                return self._deny('UNKNOWN_CAPABILITY')
        if value.task_type != 'recommend':
            if value.steps or value.dependencies:
                return self._deny('INVALID_ARGUMENT')
            return self._deny('PLAN_NEEDS_CLARIFICATION' if value.task_type == 'clarification'
                              else 'PLAN_REJECTED', clarification=value.task_type == 'clarification')
        if intent.needs_clarification:
            return self._deny('PLAN_NEEDS_CLARIFICATION', clarification=True)
        if not (intent.categories or intent.positive_features):
            return self._deny('INVALID_ARGUMENT')
        if len(names) != len(set(names)):
            return self._deny('INVALID_ARGUMENT')
        edges = [(d.before, d.after) for d in value.dependencies]
        step_edges = [(d, s.capability_name) for s in value.steps for d in s.depends_on]
        if len(edges) != len(set(edges)) or len(step_edges) != len(set(step_edges)):
            return self._deny('INVALID_ARGUMENT')
        if any(a not in names or b not in names for a, b in edges + step_edges):
            return self._deny('MISSING_DEPENDENCY')
        if set(edges) != set(step_edges):
            return self._deny('MISSING_DEPENDENCY')
        # Kahn cycle test is independent from submitted list ordering.
        remaining = set(names)
        while remaining:
            roots = {n for n in remaining if not any(b == n and a in remaining for a, b in edges)}
            if not roots:
                return self._deny('CYCLE_DETECTED')
            remaining -= roots
        if any(names.index(a) >= names.index(b) for a, b in edges):
            return self._deny('MISSING_DEPENDENCY')
        producers = {specs[n].result_key: n for n in names}
        if len(producers) != len(names):
            return self._deny('INVALID_ARGUMENT')
        for step in value.steps:
            spec = specs[step.capability_name]
            for key in spec.required_results:
                producer = producers.get(key)
                if producer is None or (producer, step.capability_name) not in edges:
                    return self._deny('MISSING_DEPENDENCY')
            ref = (spec.input_schema.id, spec.input_schema.version)
            expected = _INPUT_REFERENCES.get(ref)
            model = self.schema_catalog.get(ref)
            if (expected is None or model is None or
                step.inputs.model_dump(exclude_none=True) != expected or
                set(model.model_fields) != set(expected)):
                return self._deny('INVALID_ARGUMENT')
            # Products do not exist yet: empty tuples are schema-shape probes
            # only, never facts or values delivered to runtime. Real results
            # still undergo the unchanged Executor's input/relation validation.
            trusted_values = {'intent.effective_query': intent.effective_query,
                'context.top_k': context.top_k if context.top_k is not None else 10,
                'context.user_profile': context.user_profile, 'context.strategy': context.strategy,
                'results.products': (), 'results.inventory.available_products': ()}
            try:
                model.model_validate({k: trusted_values[v] for k, v in expected.items()}, strict=True)
            except ValidationError:
                return self._deny('INVALID_ARGUMENT')
        try:
            plan = ExecutionPlanV2.from_snapshot(snapshot, tuple(names))
        except ValueError:
            return self._deny('MISSING_DEPENDENCY')
        return StepPlannerGuardResult(True, execution_plan=plan)
