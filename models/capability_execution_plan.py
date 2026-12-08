"""V2 admission contract. Snapshot context is mandatory, never guessed."""
from pydantic import Field, ValidationInfo, field_validator, model_validator

from models.workflow_capability_schema import (
    CapabilityMetadata, Identifier, RegistrySnapshot, StepIdentifier, Version,
)


class CapabilityReference(CapabilityMetadata):
    capability_name: Identifier
    step_name: StepIdentifier
    contract_version: Version

    @field_validator('step_name')
    @classmethod
    def no_order(cls, value):
        if value in {'ORDER', 'ORDER_CREATE'}:
            raise ValueError('CAPABILITY_ORDER_FORBIDDEN')
        return value


class ExecutionPlanV2(CapabilityMetadata):
    registry_version: Identifier
    manifest_hash: str = Field(pattern=r'^[a-f0-9]{64}$')
    task_profile: Identifier
    capabilities: tuple[CapabilityReference, ...] = Field(min_length=1, max_length=10)

    @model_validator(mode='after')
    def admit(self, info: ValidationInfo):
        snapshot = (info.context or {}).get('snapshot')
        if not isinstance(snapshot, RegistrySnapshot):
            raise ValueError('CAPABILITY_SNAPSHOT_REQUIRED')
        if (self.registry_version, self.manifest_hash) != (snapshot.registry_version, snapshot.manifest_hash):
            raise ValueError('CAPABILITY_REGISTRY_MISMATCH')
        if self.task_profile != 'recommend_http_v1':
            raise ValueError('CAPABILITY_PROFILE_UNSUPPORTED')
        specs = {s.name: s for s in snapshot.capabilities}
        seen_names, seen_steps, produced = set(), set(), set()
        for reference in self.capabilities:
            spec = specs.get(reference.capability_name)
            if spec is None:
                raise ValueError('CAPABILITY_UNKNOWN')
            if (reference.step_name != spec.step_name or reference.contract_version != spec.contract_version):
                raise ValueError('CAPABILITY_REFERENCE_MISMATCH')
            if spec.step_name in {'ORDER', 'ORDER_CREATE'} or spec.side_effect_class == 'BUSINESS_WRITE':
                raise ValueError('CAPABILITY_ORDER_FORBIDDEN')
            if self.task_profile not in spec.compatible_profiles:
                raise ValueError('CAPABILITY_PROFILE_MISMATCH')
            if spec.name in seen_names or spec.step_name in seen_steps or spec.result_key in produced:
                raise ValueError('CAPABILITY_DUPLICATE_PRODUCER')
            if not set(spec.required_results) <= produced:
                raise ValueError('CAPABILITY_DEPENDENCY_ORDER')
            seen_names.add(spec.name)
            seen_steps.add(spec.step_name)
            produced.add(spec.result_key)
        if not {'products', 'inventory', 'marketing'} <= produced:
            raise ValueError('CAPABILITY_PROFILE_RESULTS_MISSING')
        return self

    @classmethod
    def from_snapshot(cls, snapshot: RegistrySnapshot, capability_names: tuple[str, ...],
                      *, task_profile: str = 'recommend_http_v1'):
        snapshot = RegistrySnapshot.model_validate(snapshot.model_dump())
        specs = {s.name: s for s in snapshot.capabilities}
        if any(name not in specs for name in capability_names):
            raise ValueError('CAPABILITY_UNKNOWN')
        return cls.model_validate({
            'registry_version': snapshot.registry_version, 'manifest_hash': snapshot.manifest_hash,
            'task_profile': task_profile,
            'capabilities': tuple(CapabilityReference(capability_name=name,
                step_name=specs[name].step_name, contract_version=specs[name].contract_version)
                for name in capability_names),
        }, context={'snapshot': snapshot})
