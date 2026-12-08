"""Explicit, non-executing Capability Registry. No Runtime or plugin loading."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable, Mapping

from pydantic import BaseModel, ValidationError

from models.workflow_capability_schema import (
    CapabilitySpec, RegistrySnapshot, SchemaRef, capability_manifest_hash,
)


class CapabilityRegistryError(ValueError):
    def __init__(self, code: str):
        self.code = self.error_code = code
        super().__init__(code)  # Never include payloads, clients or exception text.


class CapabilityRelationError(ValueError):
    """Stable business-boundary rejection; pure validators retain original cause."""
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


@dataclass(frozen=True, slots=True, kw_only=True)
class CapabilityBinding:
    """Trusted Python objects only. Not a Pydantic/JSON transport model.

    Frozen fields do not make an injected adapter's own internals immutable.
    Registry never calls any of these objects or publishes them in the manifest.
    """
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    adapter: object
    validator: Callable
    projector: Callable
    evidence_projector: Callable

    def __post_init__(self):
        if any(not isinstance(model, type) or not issubclass(model, BaseModel)
               for model in (self.input_model, self.output_model)):
            raise TypeError('CAPABILITY_BINDING_MODEL_REQUIRED')
        if not callable(getattr(self.adapter, 'run', None)):
            raise TypeError('CAPABILITY_BINDING_ADAPTER_REQUIRED')
        if any(not callable(fn) for fn in (self.validator, self.projector, self.evidence_projector)):
            raise TypeError('CAPABILITY_BINDING_CALLBACK_REQUIRED')


_PROJECTIONS = MappingProxyType({
    'none': ('NONE', frozenset()),
    'product_public_v1': ('products', frozenset({'product_id', 'name', 'category', 'price',
                                               'brand', 'tags', 'score'})),
    'inventory_public_v1': ('inventory_status', frozenset({'stock', 'status', 'source'})),
    'marketing_public_v1': ('marketing', frozenset({'product_id', 'copy'})),
})


class WorkflowCapabilityRegistry:
    def __init__(self, *, schema_catalog: Mapping[tuple[str, int], type[BaseModel]],
                 registry_version: str = 'stage10_phase1_v1'):
        # Validate a version identifier without introducing another executable schema.
        SchemaRef(id=registry_version, version=1)
        catalog = dict(schema_catalog)
        for key, model in catalog.items():
            if not isinstance(key, tuple) or len(key) != 2:
                raise CapabilityRegistryError('CAPABILITY_SCHEMA_CATALOG_INVALID')
            SchemaRef(id=key[0], version=key[1])
            if not isinstance(model, type) or not issubclass(model, BaseModel):
                raise CapabilityRegistryError('CAPABILITY_SCHEMA_CATALOG_INVALID')
        self._schema_catalog = MappingProxyType(catalog)
        self._registry_version = registry_version
        self._specs: dict[str, CapabilitySpec] = {}
        self._bindings: dict[str, CapabilityBinding] = {}
        self._snapshot: RegistrySnapshot | None = None

    @staticmethod
    def _check_rule(spec, rule):
        keys = set(rule.input_result_keys)
        required = set(spec.required_results)
        if rule.rule_id == 'RESULT_PRECEDES':
            valid = bool(keys) and keys <= required and rule.scope == 'PLAN' and rule.requirement == 'PRECEDES'
        elif rule.rule_id == 'RESULT_VALIDATED':
            valid = bool(keys) and keys <= required and rule.scope == 'RUNTIME' and rule.requirement in {'VALIDATED', 'SUCCESSFUL'}
        elif rule.rule_id == 'INVENTORY_IDS_SUBSET_OF_PRODUCTS':
            valid = (keys == {'products'} and keys <= required and spec.result_key == 'inventory'
                     and rule.scope == 'RUNTIME' and rule.requirement == 'VALIDATED')
        elif rule.rule_id == 'MARKETING_IDS_EQUAL_ALLOWED_PRODUCTS':
            valid = (keys == {'products', 'inventory'} and keys <= required and spec.result_key == 'marketing'
                     and rule.scope == 'RUNTIME' and rule.requirement == 'VALIDATED')
        elif rule.rule_id == 'CURRENT_INTENT_UNCHANGED':
            valid = not keys and rule.scope == 'RUNTIME' and rule.requirement == 'VALIDATED'
        elif rule.rule_id == 'CANDIDATE_PRICE_SNAPSHOT_UNCHANGED':
            valid = (keys == {'products'} and spec.result_key == 'products'
                     and rule.scope == 'RUNTIME' and rule.requirement == 'VALIDATED')
        else:
            valid = False
        if not valid:
            raise CapabilityRegistryError('CAPABILITY_RULE_INVALID')

    def register(self, spec: CapabilitySpec, binding: CapabilityBinding | None = None) -> None:
        if self._snapshot is not None:
            raise CapabilityRegistryError('CAPABILITY_REGISTRY_FROZEN')
        if not isinstance(spec, CapabilitySpec):
            raise CapabilityRegistryError('CAPABILITY_TYPED_SPEC_REQUIRED')
        try:
            spec = CapabilitySpec.model_validate(spec.model_dump(warnings=False))
        except ValidationError as exc:
            raise CapabilityRegistryError('CAPABILITY_SPEC_INVALID') from exc
        if spec.name in self._specs:
            raise CapabilityRegistryError('CAPABILITY_DUPLICATE_NAME')
        for field, code in (('step_name', 'CAPABILITY_DUPLICATE_STEP'),
                            ('result_key', 'CAPABILITY_DUPLICATE_RESULT')):
            if any(getattr(s, field) == getattr(spec, field) for s in self._specs.values()):
                raise CapabilityRegistryError(code)
        if spec.side_effect_class == 'BUSINESS_WRITE':
            raise CapabilityRegistryError('CAPABILITY_BUSINESS_WRITE_DISABLED')
        for ref in (spec.input_schema, spec.output_schema):
            if (ref.id, ref.version) not in self._schema_catalog:
                raise CapabilityRegistryError('CAPABILITY_SCHEMA_MISSING')
        for rule in spec.dependency_rules:
            self._check_rule(spec, rule)
        projection = spec.public_projection
        allowed = _PROJECTIONS.get(projection.id)
        if allowed is None or projection.target != allowed[0] or not set(projection.fields) <= allowed[1]:
            raise CapabilityRegistryError('CAPABILITY_PROJECTION_INVALID')
        if binding is not None:
            if not isinstance(binding, CapabilityBinding):
                raise CapabilityRegistryError('CAPABILITY_TYPED_BINDING_REQUIRED')
            # Recheck copied/mutated trusted fields, without invoking callbacks.
            binding.__post_init__()
            if (binding.input_model is not self._schema_catalog[(spec.input_schema.id, spec.input_schema.version)]
                or binding.output_model is not self._schema_catalog[(spec.output_schema.id, spec.output_schema.version)]):
                raise CapabilityRegistryError('CAPABILITY_BINDING_SCHEMA_MISMATCH')
        if len(self._specs) >= 128:
            raise CapabilityRegistryError('CAPABILITY_CATALOG_TOO_LARGE')
        # All checks complete before mutation; failed registration is atomic.
        self._specs[spec.name] = spec
        if binding is not None:
            self._bindings[spec.name] = binding

    def validate_catalog(self) -> None:
        producers = {s.result_key: s.name for s in self._specs.values()}
        graph = {}
        for spec in self._specs.values():
            if any(key not in producers for key in spec.required_results):
                raise CapabilityRegistryError('CAPABILITY_DEPENDENCY_MISSING')
            graph[spec.name] = tuple(producers[key] for key in spec.required_results)
        visiting, visited = set(), set()

        def visit(name):
            if name in visiting:
                raise CapabilityRegistryError('CAPABILITY_DEPENDENCY_CYCLE')
            if name in visited:
                return
            visiting.add(name)
            for dependency in graph[name]:
                visit(dependency)
            visiting.remove(name)
            visited.add(name)

        for name in graph:
            visit(name)

    def freeze(self) -> RegistrySnapshot:
        if self._snapshot is None:
            self.validate_catalog()
            specs = self.list_available()
            snapshot = RegistrySnapshot(registry_version=self._registry_version,
                manifest_hash=capability_manifest_hash(specs), capabilities=specs)
            self._specs = MappingProxyType(dict(self._specs))
            self._bindings = MappingProxyType(dict(self._bindings))
            self._snapshot = snapshot
        return self._snapshot

    def snapshot(self) -> RegistrySnapshot:
        if self._snapshot is None:
            raise CapabilityRegistryError('CAPABILITY_NOT_FROZEN')
        return self._snapshot

    def get_binding(self, name: str) -> CapabilityBinding:
        """Trusted Python access after freeze; never executes a Binding."""
        self.snapshot()
        if name not in self._bindings:
            raise CapabilityRegistryError('CAPABILITY_BINDING_MISSING')
        return self._bindings[name]

    def schema_models(self) -> Mapping[tuple[str, int], type[BaseModel]]:
        """Frozen schema catalog for isolated V2 validation, not JSON export."""
        self.snapshot()
        return self._schema_catalog

    def resolve(self, name_or_step: str) -> CapabilitySpec:
        spec = self._specs.get(name_or_step)
        if spec is None:
            spec = next((s for s in self._specs.values() if s.step_name == name_or_step), None)
        if spec is None:
            raise CapabilityRegistryError('CAPABILITY_NOT_FOUND')
        return spec

    def list_available(self, *, profile: str | None = None) -> tuple[CapabilitySpec, ...]:
        """Available *descriptions*, not execution readiness or authorization."""
        return tuple(sorted((s for s in self._specs.values()
                             if profile is None or profile in s.compatible_profiles), key=lambda s: s.name))
