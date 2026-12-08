"""Three metadata descriptions plus explicit isolated legacy-port Bindings.

The schema catalog declares references only; default Registry has no Bindings.
Optional wrappers reuse the existing boundary checks lazily. No concrete Agent
construction, Graph wiring, database/client construction or default execution.
"""
from types import MappingProxyType
from typing import Literal, Mapping

from pydantic import Field

from models.schemas import Product, UserProfile, ProductRecResult, InventoryResult, MarketingCopyResult
from models.workflow_capability_schema import (
    CapabilityMetadata, CapabilitySpec, DependencyRule, PublicProjectionSpec, SchemaRef,
)
from services.workflow_capability_registry import CapabilityBinding, WorkflowCapabilityRegistry


class ProductCapabilityInput(CapabilityMetadata):
    query: str = Field(max_length=2000)
    user_profile: UserProfile | None = None
    num_items: int = Field(ge=1, le=20)
    strategy: Literal['relevance', 'value'] | None = None


class InventoryCapabilityInput(CapabilityMetadata):
    products: tuple[Product, ...] = Field(max_length=2000)


class MarketingCapabilityInput(CapabilityMetadata):
    products: tuple[Product, ...] = Field(max_length=20)
    user_profile: UserProfile | None = None


# Trusted explicit schema references; not paths resolved with importlib/eval.
# Existing Result models are reused without altering their production contracts.
DEFAULT_SCHEMA_CATALOG = MappingProxyType({
    ('product_input', 1): ProductCapabilityInput,
    ('product_result', 1): ProductRecResult,
    ('inventory_input', 1): InventoryCapabilityInput,
    ('inventory_result', 1): InventoryResult,
    ('marketing_input', 1): MarketingCapabilityInput,
    ('marketing_result', 1): MarketingCopyResult,
})


def _before(keys):
    return DependencyRule(rule_id='RESULT_PRECEDES', input_result_keys=keys,
        requirement='PRECEDES', scope='PLAN', failure_code='CAPABILITY_DEPENDENCY_ORDER')


def _validated(keys):
    return DependencyRule(rule_id='RESULT_VALIDATED', input_result_keys=keys,
        requirement='VALIDATED', scope='RUNTIME', failure_code='CAPABILITY_DEPENDENCY_INVALID')


PRODUCT_RETRIEVAL_SPEC = CapabilitySpec(
    name='product_retrieval', step_name='PRODUCT_RETRIEVAL',
    input_schema=SchemaRef(id='product_input', version=1),
    output_schema=SchemaRef(id='product_result', version=1),
    required_results=(), dependency_rules=(), side_effect_class='READ_ONLY',
    public_projection=PublicProjectionSpec(id='product_public_v1', target='products',
        fields=('product_id', 'name', 'category', 'price', 'brand', 'tags', 'score')),
    evidence_fields=('product_ids', 'product_count', 'candidate_prices', 'degraded'),
    result_key='products', contract_version=1, compatible_profiles=('recommend_http_v1',),
)

INVENTORY_CHECK_SPEC = CapabilitySpec(
    name='inventory_check', step_name='INVENTORY_CHECK',
    input_schema=SchemaRef(id='inventory_input', version=1),
    output_schema=SchemaRef(id='inventory_result', version=1),
    required_results=('products',),
    dependency_rules=(_before(('products',)), _validated(('products',)),
        DependencyRule(rule_id='INVENTORY_IDS_SUBSET_OF_PRODUCTS', input_result_keys=('products',),
            requirement='VALIDATED', scope='RUNTIME', failure_code='ADAPTER_FOREIGN_INVENTORY_ID')),
    side_effect_class='READ_ONLY',
    public_projection=PublicProjectionSpec(id='inventory_public_v1', target='inventory_status',
        fields=('stock', 'status', 'source')),
    evidence_fields=('stock_states', 'allowed_product_ids', 'degraded'),
    result_key='inventory', contract_version=1, compatible_profiles=('recommend_http_v1',),
)

MARKETING_GENERATION_SPEC = CapabilitySpec(
    name='marketing_generation', step_name='MARKETING_GENERATION',
    input_schema=SchemaRef(id='marketing_input', version=1),
    output_schema=SchemaRef(id='marketing_result', version=1),
    required_results=('products', 'inventory'),
    dependency_rules=(_before(('products', 'inventory')), _validated(('products', 'inventory')),
        DependencyRule(rule_id='MARKETING_IDS_EQUAL_ALLOWED_PRODUCTS', input_result_keys=('products', 'inventory'),
            requirement='VALIDATED', scope='RUNTIME', failure_code='ADAPTER_MARKETING_IDS_MISMATCH')),
    # Conservative capability description: real implementation can cost tokens.
    # Registry does NOT invoke inference or build a client.
    side_effect_class='EXTERNAL_INFERENCE',
    public_projection=PublicProjectionSpec(id='marketing_public_v1', target='marketing',
        fields=('product_id', 'copy')),
    evidence_fields=('copy_ids', 'copy_count', 'degraded'),
    result_key='marketing', contract_version=1, compatible_profiles=('recommend_http_v1',),
)


def build_default_registry(*, bindings: Mapping[str, CapabilityBinding] | None = None,
                           registry_version: str = 'stage10_phase1_v1') -> WorkflowCapabilityRegistry:
    """Build metadata only by default. Caller may explicitly supply fake Bindings.

    Not wired into any Runtime. Bound callbacks are stored, never called here.
    Unknown binding names fail instead of being silently ignored.
    """
    specs = (PRODUCT_RETRIEVAL_SPEC, INVENTORY_CHECK_SPEC, MARKETING_GENERATION_SPEC)
    provided = dict(bindings) if bindings is not None else {}
    if set(provided) - {s.name for s in specs}:
        from services.workflow_capability_registry import CapabilityRegistryError
        raise CapabilityRegistryError('CAPABILITY_UNKNOWN_BINDING')
    registry = WorkflowCapabilityRegistry(schema_catalog=DEFAULT_SCHEMA_CATALOG,
                                          registry_version=registry_version)
    for spec in specs:
        registry.register(spec, provided.get(spec.name))
    return registry


def _legacy_view(state):
    from types import SimpleNamespace
    if state.context is None:
        from services.workflow_capability_registry import CapabilityRelationError
        raise CapabilityRelationError('CAPABILITY_CONTEXT_MISSING')
    context = state.context
    return SimpleNamespace(intent=context.intent, user_profile=context.workflow.user_profile,
        strategy=context.workflow.strategy, top_k=context.workflow.top_k,
        results={key: result.payload for key, result in state.results.items() if result.status == 'SUCCESS'})


class LegacyCapabilityAdapter:
    """Conversion only: typed CapabilityInput -> unchanged injected .run kwargs."""
    def __init__(self, delegate, *, step_name, input_model):
        if not callable(getattr(delegate, 'run', None)):
            raise TypeError('CAPABILITY_ADAPTER_RUN_REQUIRED')
        self.delegate, self.step_name, self.input_model = delegate, step_name, input_model

    def build_input(self, state):
        from services.query_agent_adapter import QueryAgentAdapter
        arguments = QueryAgentAdapter()._arguments(_legacy_view(state), self.step_name)
        if 'products' in arguments:
            arguments['products'] = tuple(arguments['products'])
        return self.input_model.model_validate(arguments)

    async def run(self, value):
        from copy import deepcopy
        arguments = {key: getattr(value, key) for key in type(value).model_fields}
        if 'products' in arguments:
            arguments['products'] = list(arguments['products'])
        return await self.delegate.run(**deepcopy(arguments))


def _validate_legacy_relation(step, input_value, output, state):
    import re
    from pydantic import ValidationError
    from services.query_agent_adapter import QueryAgentAdapter, STEPS
    from services.workflow_capability_registry import CapabilityRelationError
    if output.agent_name != STEPS[step][1]:
        raise CapabilityRelationError('CAPABILITY_AGENT_NAME_INVALID')
    try:
        # Reuse exact candidate/price/brand/stock/copy checks, not new filters.
        QueryAgentAdapter._payload(_legacy_view(state), step, output)
    except ValidationError:
        raise
    except ValueError as exc:
        code = str(exc)
        code = code if re.fullmatch(r'[A-Z][A-Z0-9_]{0,63}', code) else 'CAPABILITY_RELATION_INVALID'
        raise CapabilityRelationError(code) from exc
    return True


def validate_product_relation(input_value, output, state):
    return _validate_legacy_relation('PRODUCT_RETRIEVAL', input_value, output, state)


def validate_inventory_relation(input_value, output, state):
    return _validate_legacy_relation('INVENTORY_CHECK', input_value, output, state)


def validate_marketing_relation(input_value, output, state):
    return _validate_legacy_relation('MARKETING_GENERATION', input_value, output, state)


def _safe_result_projection(output):
    from models.schemas import PublicAgentData, PublicAgentResult
    value = output.model_dump(warnings=False, exclude={'data', 'prompt_template_used'})
    value['data'] = PublicAgentData.model_validate(output.data).model_dump(exclude_none=True)
    value['error'] = PublicAgentResult.safe_error(output.error)
    return value


def _reserved_evidence_projection(output):
    # Full per-result evidence export is intentionally not part of Phase 2.
    return {'degraded': output.degraded}


def build_execution_registry(*, product_adapter, inventory_adapter, marketing_adapter,
                             registry_version='stage10_phase1_v1'):
    """Explicit V2 composition. No Agent creation or automatic HTTP migration."""
    definitions = (
        (PRODUCT_RETRIEVAL_SPEC, product_adapter, ProductCapabilityInput, validate_product_relation),
        (INVENTORY_CHECK_SPEC, inventory_adapter, InventoryCapabilityInput, validate_inventory_relation),
        (MARKETING_GENERATION_SPEC, marketing_adapter, MarketingCapabilityInput, validate_marketing_relation),
    )
    bindings = {spec.name: CapabilityBinding(input_model=model,
        output_model=DEFAULT_SCHEMA_CATALOG[(spec.output_schema.id, spec.output_schema.version)],
        adapter=LegacyCapabilityAdapter(delegate, step_name=spec.step_name, input_model=model),
        validator=validator, projector=_safe_result_projection,
        evidence_projector=_reserved_evidence_projection)
        for spec, delegate, model, validator in definitions}
    return build_default_registry(bindings=bindings, registry_version=registry_version)
