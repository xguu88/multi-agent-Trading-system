"""Phase 1 metadata only. No executable paths, clients or Agent instances."""
from __future__ import annotations

import hashlib
import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Identifier = Annotated[str, Field(pattern=r'^[a-z][a-z0-9_]{0,63}$')]
StepIdentifier = Annotated[str, Field(pattern=r'^[A-Z][A-Z0-9_]{0,63}$')]
Version = Annotated[int, Field(ge=1, le=1_000_000)]
RuleId = Literal[
    'RESULT_PRECEDES', 'RESULT_VALIDATED', 'INVENTORY_IDS_SUBSET_OF_PRODUCTS',
    'MARKETING_IDS_EQUAL_ALLOWED_PRODUCTS', 'CURRENT_INTENT_UNCHANGED',
    'CANDIDATE_PRICE_SNAPSHOT_UNCHANGED',
]
EvidenceField = Literal[
    'product_ids', 'product_count', 'candidate_prices', 'stock_states',
    'allowed_product_ids', 'copy_ids', 'copy_count', 'degraded',
]
PublicField = Literal['product_id', 'name', 'category', 'price', 'brand', 'tags',
                      'score', 'stock', 'status', 'source', 'copy']


class CapabilityMetadata(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True,
                              revalidate_instances='always')


class SchemaRef(CapabilityMetadata):
    id: Identifier
    version: Version


class DependencyRule(CapabilityMetadata):
    rule_id: RuleId
    input_result_keys: tuple[Identifier, ...] = Field(max_length=16)
    requirement: Literal['SUCCESSFUL', 'VALIDATED', 'PRECEDES']
    scope: Literal['PLAN', 'RUNTIME']
    failure_code: StepIdentifier

    @model_validator(mode='after')
    def unique_inputs(self):
        if len(set(self.input_result_keys)) != len(self.input_result_keys):
            raise ValueError('CAPABILITY_RULE_DUPLICATE_INPUT')
        return self


class PublicProjectionSpec(CapabilityMetadata):
    id: Identifier
    target: Literal['NONE', 'products', 'inventory_status', 'marketing']
    fields: tuple[PublicField, ...] = Field(default=(), max_length=16)

    @model_validator(mode='after')
    def bounded_projection(self):
        if len(set(self.fields)) != len(self.fields):
            raise ValueError('CAPABILITY_PROJECTION_DUPLICATE_FIELD')
        if (self.target == 'NONE') != (not self.fields):
            raise ValueError('CAPABILITY_PROJECTION_FIELDS_INVALID')
        return self


class CapabilitySpec(CapabilityMetadata):
    name: Identifier
    step_name: StepIdentifier
    input_schema: SchemaRef
    output_schema: SchemaRef
    required_results: tuple[Identifier, ...] = Field(max_length=16)
    dependency_rules: tuple[DependencyRule, ...] = Field(max_length=32)
    side_effect_class: Literal['PURE', 'READ_ONLY', 'EXTERNAL_INFERENCE', 'BUSINESS_WRITE']
    public_projection: PublicProjectionSpec
    evidence_fields: tuple[EvidenceField, ...] = Field(max_length=16)
    result_key: Identifier
    contract_version: Version
    compatible_profiles: tuple[Identifier, ...] = Field(min_length=1, max_length=16)

    @model_validator(mode='after')
    def unique_collections(self):
        for values in (self.required_results, self.evidence_fields, self.compatible_profiles):
            if len(set(values)) != len(values):
                raise ValueError('CAPABILITY_DUPLICATE_METADATA')
        rules = [(r.rule_id, r.input_result_keys, r.requirement, r.scope) for r in self.dependency_rules]
        if len(set(rules)) != len(rules):
            raise ValueError('CAPABILITY_DUPLICATE_RULE')
        return self


def capability_manifest_hash(capabilities: tuple[CapabilitySpec, ...]) -> str:
    """Hash specs only. Binding identity and registry version are not content."""
    payload = [spec.model_dump(mode='json') for spec in sorted(capabilities, key=lambda s: s.name)]
    encoded = json.dumps(payload, sort_keys=True, separators=(',', ':'),
                         ensure_ascii=True, allow_nan=False).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


class RegistrySnapshot(CapabilityMetadata):
    registry_version: Identifier
    manifest_hash: str = Field(pattern=r'^[a-f0-9]{64}$')
    capabilities: tuple[CapabilitySpec, ...] = Field(max_length=128)

    @model_validator(mode='after')
    def consistent_manifest(self):
        for field in ('name', 'step_name', 'result_key'):
            values = [getattr(spec, field) for spec in self.capabilities]
            if len(set(values)) != len(values):
                raise ValueError('CAPABILITY_SNAPSHOT_DUPLICATE')
        if tuple(sorted(self.capabilities, key=lambda s: s.name)) != self.capabilities:
            raise ValueError('CAPABILITY_SNAPSHOT_ORDER_INVALID')
        if self.manifest_hash != capability_manifest_hash(self.capabilities):
            raise ValueError('CAPABILITY_SNAPSHOT_HASH_INVALID')
        return self

    @property
    def capability_count(self) -> int:
        return len(self.capabilities)

    def to_manifest(self) -> dict:
        """Fresh JSON-compatible metadata; never expose a Binding."""
        return {'capability_count': self.capability_count, 'version': self.registry_version,
                'manifest_hash': self.manifest_hash,
                'capabilities': [spec.model_dump(mode='json') for spec in self.capabilities]}
