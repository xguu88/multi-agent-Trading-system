"""Isolated V2 State. Typed JSON transport is rechecked against output models."""
from typing import Literal

from pydantic import Field, JsonValue, ValidationInfo, model_validator

from models.capability_execution_plan import ExecutionPlanV2
from models.query_intent_schema import ValidatedUserIntent
from models.query_workflow_context import QueryWorkflowContext
from models.workflow_capability_schema import CapabilityMetadata, Identifier, SchemaRef, StepIdentifier, Version


class CapabilityExecutionContext(CapabilityMetadata):
    intent: ValidatedUserIntent
    workflow: QueryWorkflowContext = Field(default_factory=QueryWorkflowContext)


class CapabilityExecutionErrorInfo(CapabilityMetadata):
    code: StepIdentifier
    stage: StepIdentifier
    capability_name: Identifier
    error_type: str | None = Field(default=None, max_length=64)


class CapabilityExecutionEvidence(CapabilityMetadata):
    capability_name: Identifier
    start: float = Field(ge=0, allow_inf_nan=False)
    end: float = Field(ge=0, allow_inf_nan=False)
    duration_ms: float = Field(ge=0, allow_inf_nan=False)
    status: Literal['SUCCESS', 'FAILED', 'CANCELLED']
    result_key: Identifier
    error_code: StepIdentifier | None = None

    @model_validator(mode='after')
    def timing_and_status(self):
        if self.end < self.start or (self.status == 'SUCCESS') != (self.error_code is None):
            raise ValueError('CAPABILITY_EVIDENCE_INVALID')
        if abs(self.duration_ms - (self.end - self.start) * 1000) > 0.01:
            raise ValueError('CAPABILITY_EVIDENCE_TIMING_INVALID')
        return self


class CapabilityResultEnvelope(CapabilityMetadata):
    capability_name: Identifier
    contract_version: Version
    schema_ref: SchemaRef
    status: Literal['SUCCESS', 'FAILED']
    degraded: bool
    payload: dict[str, JsonValue] | None

    @model_validator(mode='after')
    def payload_contract(self):
        if (self.status == 'SUCCESS') != (self.payload is not None):
            raise ValueError('CAPABILITY_PAYLOAD_STATUS_MISMATCH')
        return self


class CapabilityGraphState(CapabilityMetadata):
    registry_version: Identifier
    manifest_hash: str = Field(pattern=r'^[a-f0-9]{64}$')
    plan: ExecutionPlanV2
    results: dict[str, CapabilityResultEnvelope] = Field(default_factory=dict)
    completed_steps: tuple[str, ...] = Field(default=(), max_length=10)
    current_step: str | None = None
    error: CapabilityExecutionErrorInfo | None = None
    context: CapabilityExecutionContext | None = None
    evidence: tuple[CapabilityExecutionEvidence, ...] = Field(default=(), max_length=10)

    @model_validator(mode='after')
    def explicit_results(self, info: ValidationInfo):
        validation = info.context or {}
        snapshot, catalog = validation.get('snapshot'), validation.get('schema_catalog')
        if snapshot is None or catalog is None:
            raise ValueError('CAPABILITY_STATE_VALIDATION_CONTEXT_REQUIRED')
        if (self.registry_version, self.manifest_hash) != (self.plan.registry_version, self.plan.manifest_hash):
            raise ValueError('CAPABILITY_STATE_REGISTRY_MISMATCH')
        planned = tuple(r.step_name for r in self.plan.capabilities)
        if self.completed_steps != planned[:len(self.completed_steps)]:
            raise ValueError('CAPABILITY_INVALID_PROGRESS')
        specs = {s.name: s for s in snapshot.capabilities}
        refs = {r.capability_name: r for r in self.plan.capabilities}
        expected = {specs[r.capability_name].result_key for r in self.plan.capabilities[:len(self.completed_steps)]}
        if self.error is not None:
            if self.error.capability_name not in refs:
                raise ValueError('CAPABILITY_FOREIGN_FAILURE')
            failed = specs[self.error.capability_name]
            if self.current_step != failed.step_name or failed.result_key in expected:
                raise ValueError('CAPABILITY_INVALID_FAILURE_PROGRESS')
            expected.add(failed.result_key)
        elif self.current_step is not None and (not self.completed_steps or self.current_step != self.completed_steps[-1]):
            raise ValueError('CAPABILITY_INVALID_CURRENT_STEP')
        if set(self.results) != expected:
            raise ValueError('CAPABILITY_RESULT_KEYS_INVALID')
        for key, envelope in self.results.items():
            if envelope.capability_name not in refs:
                raise ValueError('CAPABILITY_FOREIGN_RESULT')
            spec = specs[envelope.capability_name]
            if (key != spec.result_key or envelope.contract_version != spec.contract_version
                or envelope.schema_ref != spec.output_schema):
                raise ValueError('CAPABILITY_ENVELOPE_MISMATCH')
            failed = self.error is not None and self.error.capability_name == envelope.capability_name
            if (envelope.status == 'FAILED') != failed:
                raise ValueError('CAPABILITY_RESULT_STATUS_INVALID')
            if envelope.payload is not None:
                model = catalog.get((spec.output_schema.id, spec.output_schema.version))
                if model is None:
                    raise ValueError('CAPABILITY_OUTPUT_SCHEMA_MISSING')
                parsed = model.model_validate(envelope.payload, strict=True)
                if parsed.success is not True or parsed.degraded != envelope.degraded:
                    raise ValueError('CAPABILITY_PAYLOAD_RESULT_MISMATCH')
        if len(self.evidence) != len(self.completed_steps) + int(self.error is not None):
            raise ValueError('CAPABILITY_EVIDENCE_COUNT_INVALID')
        for index, record in enumerate(self.evidence):
            expected_name = (self.plan.capabilities[index].capability_name if index < len(self.completed_steps)
                             else self.error.capability_name)
            if record.capability_name != expected_name or record.result_key != specs[expected_name].result_key:
                raise ValueError('CAPABILITY_EVIDENCE_ORDER_INVALID')
            if (record.status == 'SUCCESS') != (index < len(self.completed_steps)):
                raise ValueError('CAPABILITY_EVIDENCE_STATUS_INVALID')
            if index >= len(self.completed_steps) and record.error_code != self.error.code:
                raise ValueError('CAPABILITY_EVIDENCE_ERROR_MISMATCH')
        return self
