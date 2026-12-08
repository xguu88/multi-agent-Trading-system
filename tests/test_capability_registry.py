"""Metadata-only Registry tests. No real Agent or execution dependency."""
from dataclasses import FrozenInstanceError
import json

import pytest
from pydantic import BaseModel, ValidationError

from models.workflow_capability_schema import CapabilitySpec, DependencyRule, SchemaRef
from services.workflow_capability_definitions import (
    DEFAULT_SCHEMA_CATALOG, PRODUCT_RETRIEVAL_SPEC, INVENTORY_CHECK_SPEC,
    MARKETING_GENERATION_SPEC, build_default_registry,
)
from services.workflow_capability_registry import (
    CapabilityBinding, CapabilityRegistryError, WorkflowCapabilityRegistry,
)
from models.workflow_capability_schema import RegistrySnapshot


SPECS = (PRODUCT_RETRIEVAL_SPEC, INVENTORY_CHECK_SPEC, MARKETING_GENERATION_SPEC)


def registry():
    return WorkflowCapabilityRegistry(schema_catalog=DEFAULT_SCHEMA_CATALOG,
                                      registry_version='test_v1')


class FakeAdapter:
    async def run(self, **kwargs):
        raise AssertionError('REGISTRY_MUST_NOT_EXECUTE')


def forbidden(*args, **kwargs):
    raise AssertionError('REGISTRY_MUST_NOT_EXECUTE')


def binding(spec=PRODUCT_RETRIEVAL_SPEC):
    return CapabilityBinding(
        input_model=DEFAULT_SCHEMA_CATALOG[(spec.input_schema.id, spec.input_schema.version)],
        output_model=DEFAULT_SCHEMA_CATALOG[(spec.output_schema.id, spec.output_schema.version)],
        adapter=FakeAdapter(), validator=forbidden,
        projector=forbidden, evidence_projector=forbidden,
    )


@pytest.mark.parametrize('field,value,code', [
    ('name', 'product_retrieval', 'CAPABILITY_DUPLICATE_NAME'),
    ('step_name', 'PRODUCT_RETRIEVAL', 'CAPABILITY_DUPLICATE_STEP'),
    ('result_key', 'products', 'CAPABILITY_DUPLICATE_RESULT'),
])
def test_duplicates_rejected_atomically(field, value, code):
    r = registry()
    r.register(PRODUCT_RETRIEVAL_SPEC)
    with pytest.raises(CapabilityRegistryError, match=code):
        r.register(INVENTORY_CHECK_SPEC.model_copy(update={field: value}))
    assert r.list_available() == (PRODUCT_RETRIEVAL_SPEC,)


def test_unknown_dependency_rule_rejected_even_constructed():
    rule = DependencyRule.model_construct(rule_id='RUN_SQL', input_result_keys=('products',),
        requirement='VALIDATED', scope='RUNTIME', failure_code='BAD_RULE')
    r = registry()
    with pytest.raises(CapabilityRegistryError, match='CAPABILITY_SPEC_INVALID'):
        r.register(INVENTORY_CHECK_SPEC.model_copy(update={'dependency_rules': (rule,)}))
    assert r.list_available() == ()


def test_unknown_rule_plain_schema_rejected():
    with pytest.raises(ValidationError):
        DependencyRule(rule_id='RUN_SQL', input_result_keys=(), requirement='VALIDATED',
                       scope='RUNTIME', failure_code='BAD_RULE')


def test_cycle_rejected_without_partial_freeze():
    r = registry()
    r.register(PRODUCT_RETRIEVAL_SPEC.model_copy(update={'required_results': ('marketing',)}))
    r.register(INVENTORY_CHECK_SPEC)
    r.register(MARKETING_GENERATION_SPEC)
    with pytest.raises(CapabilityRegistryError, match='CAPABILITY_DEPENDENCY_CYCLE'):
        r.freeze()
    with pytest.raises(CapabilityRegistryError, match='CAPABILITY_NOT_FROZEN'):
        r.snapshot()


def test_missing_dependency_refused():
    r = registry()
    r.register(MARKETING_GENERATION_SPEC)
    with pytest.raises(CapabilityRegistryError, match='CAPABILITY_DEPENDENCY_MISSING'):
        r.validate_catalog()


def test_self_dependency_rejected():
    r = registry()
    r.register(PRODUCT_RETRIEVAL_SPEC.model_copy(update={'required_results': ('products',)}))
    with pytest.raises(CapabilityRegistryError, match='CAPABILITY_DEPENDENCY_CYCLE'):
        r.freeze()


def test_freeze_is_deeply_immutable_and_idempotent():
    r = build_default_registry()
    snap = r.freeze()
    assert r.freeze() is snap and r.snapshot() is snap
    with pytest.raises(CapabilityRegistryError, match='CAPABILITY_REGISTRY_FROZEN'):
        r.register(PRODUCT_RETRIEVAL_SPEC)
    with pytest.raises(ValidationError):
        snap.registry_version = 'changed'
    with pytest.raises(ValidationError):
        snap.capabilities[0].input_schema.version = 99
    with pytest.raises(TypeError):
        snap.capabilities[0] = PRODUCT_RETRIEVAL_SPEC
    with pytest.raises(AttributeError):
        snap.capabilities[0].required_results.append('private')
    exported = snap.to_manifest()
    exported['capabilities'].clear()
    assert snap.capability_count == 3


def test_hash_stable_for_registration_order_and_not_bindings_or_version():
    a, b = registry(), registry()
    for spec in SPECS:
        a.register(spec, binding(spec))
    for spec in reversed(SPECS):
        b.register(spec)
    assert a.freeze().manifest_hash == b.freeze().manifest_hash
    assert a.freeze().manifest_hash == build_default_registry(registry_version='another_v2').freeze().manifest_hash


def test_hash_changes_on_spec_change():
    a, b = registry(), registry()
    for spec in SPECS:
        a.register(spec)
        b.register(spec.model_copy(update={'contract_version': 2}))
    assert a.freeze().manifest_hash != b.freeze().manifest_hash


def test_default_manifest_and_resolution():
    r = build_default_registry()
    r.validate_catalog()
    snap = r.freeze()
    assert snap.capability_count == 3
    assert {s.step_name for s in snap.capabilities} == {
        'PRODUCT_RETRIEVAL', 'INVENTORY_CHECK', 'MARKETING_GENERATION'}
    assert r.resolve('product_retrieval') == PRODUCT_RETRIEVAL_SPEC
    assert r.resolve('INVENTORY_CHECK') == INVENTORY_CHECK_SPEC
    assert len(r.list_available(profile='recommend_http_v1')) == 3
    assert r.list_available(profile='unsupported_v1') == ()
    assert json.loads(snap.model_dump_json())['registry_version'] == snap.registry_version
    assert 'adapter' not in snap.model_dump_json()


def test_business_write_refused():
    r = registry()
    with pytest.raises(CapabilityRegistryError, match='CAPABILITY_BUSINESS_WRITE_DISABLED'):
        r.register(PRODUCT_RETRIEVAL_SPEC.model_copy(update={'side_effect_class': 'BUSINESS_WRITE'}))


def test_schema_version_missing_refused():
    r = registry()
    spec = PRODUCT_RETRIEVAL_SPEC.model_copy(update={'input_schema': SchemaRef(id='product_input', version=2)})
    with pytest.raises(CapabilityRegistryError, match='CAPABILITY_SCHEMA_MISSING'):
        r.register(spec)


def test_binding_model_mismatch_refused():
    bad = CapabilityBinding(input_model=BaseModel, output_model=binding().output_model,
        adapter=FakeAdapter(), validator=forbidden, projector=forbidden, evidence_projector=forbidden)
    with pytest.raises(CapabilityRegistryError, match='CAPABILITY_BINDING_SCHEMA_MISMATCH'):
        registry().register(PRODUCT_RETRIEVAL_SPEC, bad)


def test_binding_is_not_json_and_is_frozen():
    with pytest.raises(TypeError):
        CapabilityBinding(**json.loads('{"input_model":"a.b.Model","output_model":"a.b.Model",'
            '"adapter":null,"validator":null,"projector":null,"evidence_projector":null}'))
    b = binding()
    with pytest.raises(FrozenInstanceError):
        b.adapter = FakeAdapter()


def test_registry_never_calls_adapter_or_callbacks():
    r = registry()
    for spec in SPECS:
        r.register(spec, binding(spec))
    r.validate_catalog()
    r.freeze()
    r.snapshot()
    r.resolve('product_retrieval')
    r.list_available()
    assert not hasattr(r, 'execute') and not hasattr(r, 'run')


@pytest.mark.parametrize('update', [
    {'function': 'call'}, {'agent': FakeAdapter()}, {'name': 'agents.ProductAgent'},
    {'contract_version': True}, {'required_results': ['products']},
    {'evidence_fields': ('raw_query',)},
])
def test_strict_metadata_rejects_unknown_objects_paths_and_fields(update):
    value = PRODUCT_RETRIEVAL_SPEC.model_dump()
    value.update(update)
    with pytest.raises(ValidationError):
        CapabilitySpec.model_validate(value)


def test_rule_references_must_match_contract():
    rule = INVENTORY_CHECK_SPEC.dependency_rules[-1].model_copy(
        update={'input_result_keys': ('marketing',)})
    with pytest.raises(CapabilityRegistryError, match='CAPABILITY_RULE_INVALID'):
        registry().register(INVENTORY_CHECK_SPEC.model_copy(update={'dependency_rules': (rule,)}))


def test_invalid_projection_refused():
    projection = PRODUCT_RETRIEVAL_SPEC.public_projection.model_copy(update={'id': 'raw_agent_data'})
    with pytest.raises(CapabilityRegistryError, match='CAPABILITY_PROJECTION_INVALID'):
        registry().register(PRODUCT_RETRIEVAL_SPEC.model_copy(update={'public_projection': projection}))


def test_empty_registry_hash_and_unknown_resolution():
    r = registry()
    with pytest.raises(CapabilityRegistryError, match='CAPABILITY_NOT_FOUND'):
        r.resolve('unknown')
    assert r.freeze().capability_count == 0


@pytest.mark.parametrize('payload', [
    {'id': 'product_input', 'version': True},
    {'id': 'product_input', 'version': '1'},
    {'id': 'product_input', 'version': 0},
    {'id': 'models.schemas.Product', 'version': 1},
    {'id': 'product_input', 'version': 1, 'client': 'secret'},
])
def test_schema_ref_strict_contract(payload):
    with pytest.raises(ValidationError):
        SchemaRef.model_validate(payload)


def test_snapshot_roundtrip_and_tamper_rejected():
    snap = build_default_registry().freeze()
    assert RegistrySnapshot.model_validate_json(snap.model_dump_json()) == snap
    value = snap.model_dump(mode='json')
    value['manifest_hash'] = '0' * 64
    with pytest.raises(ValidationError, match='CAPABILITY_SNAPSHOT_HASH_INVALID'):
        RegistrySnapshot.model_validate_json(json.dumps(value))


def test_rule_wrong_scope_refused():
    rule = INVENTORY_CHECK_SPEC.dependency_rules[-1].model_copy(update={'scope': 'PLAN'})
    with pytest.raises(CapabilityRegistryError, match='CAPABILITY_RULE_INVALID'):
        registry().register(INVENTORY_CHECK_SPEC.model_copy(update={'dependency_rules': (rule,)}))


def test_unknown_default_binding_not_ignored():
    with pytest.raises(CapabilityRegistryError, match='CAPABILITY_UNKNOWN_BINDING'):
        build_default_registry(bindings={'unregistered': binding()})


def test_schema_catalog_copied_not_owned_by_caller():
    catalog = dict(DEFAULT_SCHEMA_CATALOG)
    r = WorkflowCapabilityRegistry(schema_catalog=catalog)
    catalog.clear()
    r.register(PRODUCT_RETRIEVAL_SPEC)
    assert r.freeze().capability_count == 1


def test_cross_process_manifest_hash_stable():
    import os
    import subprocess
    import sys
    code = ('from services.workflow_capability_definitions import build_default_registry; '
            'print(build_default_registry().freeze().manifest_hash)')
    hashes = [subprocess.run([sys.executable, '-B', '-c', code],
        env={**os.environ, 'PYTHONHASHSEED': seed}, capture_output=True, text=True,
        check=True, timeout=20).stdout.strip() for seed in ('11', '999')]
    assert hashes == [build_default_registry().freeze().manifest_hash] * 2


def test_new_modules_do_not_import_or_wire_runtime():
    import ast
    from pathlib import Path
    for path in ('models/workflow_capability_schema.py', 'services/workflow_capability_registry.py',
                 'services/workflow_capability_definitions.py'):
        tree = ast.parse(Path(path).read_text(encoding='utf-8'))
        modules = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        assert not any(m and m.startswith(('agents', 'orchestrator', 'redis', 'sqlalchemy', 'langchain'))
                       for m in modules)
