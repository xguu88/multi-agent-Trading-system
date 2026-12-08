"""Independent V2 graph tests: synthetic ports only, no real Agent calls."""
import asyncio
import ast
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from models.capability_execution_plan import CapabilityReference, ExecutionPlanV2
from models.query_intent_schema import ValidatedUserIntent
from models.query_workflow_context import QueryWorkflowContext
from models.schemas import Product, ProductRecResult, InventoryResult, MarketingCopyResult, StockState
from orchestrator.capability_graph_state import CapabilityExecutionContext, CapabilityResultEnvelope
from orchestrator.capability_graph_executor import CapabilityGraphExecutor
from orchestrator.capability_node_factory import CapabilityExecutionError
from services.workflow_capability_definitions import build_default_registry, build_execution_registry

NAMES = ('product_retrieval', 'inventory_check', 'marketing_generation')


class FakePort:
    def __init__(self, role, result=None, error=None):
        self.role, self.result, self.error, self.calls = role, result, error, []

    async def run(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        if self.result is not None:
            return self.result
        if self.role == 'product':
            return ProductRecResult(products=[Product(product_id='SYNTHETIC', name='合成手机',
                category='手机', brand='Synthetic', price=3999, stock=2, tags=['拍照', '旅行'], score=.9)])
        if self.role == 'inventory':
            products = kwargs['products']
            return InventoryResult(available_products=[p.product_id for p in products],
                stock_states={p.product_id: StockState(stock=2, status='confirmed_in_stock', source='database')
                              for p in products})
        return MarketingCopyResult(copies=[{'product_id': p.product_id, 'copy': '合成测试文案'}
                                           for p in kwargs['products']])


def setup(*, product=None, inventory=None, marketing=None):
    ports = (product or FakePort('product'), inventory or FakePort('inventory'), marketing or FakePort('marketing'))
    registry = build_execution_registry(product_adapter=ports[0], inventory_adapter=ports[1], marketing_adapter=ports[2])
    executor = CapabilityGraphExecutor(registry)
    plan = ExecutionPlanV2.from_snapshot(executor.snapshot, NAMES)
    context = CapabilityExecutionContext(intent=ValidatedUserIntent(raw_query='旅行拍照手机5000以内',
        effective_query='旅行拍照手机5000以内', categories=['手机'], price_max=5000,
        positive_features=['拍照'], occasion='旅行', confidence=1., source='RULE'),
        workflow=QueryWorkflowContext(top_k=3, strategy='relevance'))
    return executor, plan, context, ports


def initial(executor, plan, context):
    return executor.factory.validate_state({'registry_version': executor.snapshot.registry_version,
        'manifest_hash': executor.snapshot.manifest_hash, 'plan': plan, 'context': context})


def execute(**kwargs):
    executor, plan, context, ports = setup(**kwargs)
    return asyncio.run(executor.execute(plan, context=context)), ports


def test_registry_generates_callable_and_full_graph_executes_once():
    executor, plan, context, ports = setup()
    assert callable(executor.factory.create_node('product_retrieval'))
    result = asyncio.run(executor.execute(plan, context=context))
    assert result.error is None and result.current_step is None
    assert result.completed_steps == ('PRODUCT_RETRIEVAL', 'INVENTORY_CHECK', 'MARKETING_GENERATION')
    assert set(result.results) == {'products', 'inventory', 'marketing'}
    assert [len(p.calls) for p in ports] == [1, 1, 1]
    assert result.results['products'].payload['products'][0]['product_id'] == 'SYNTHETIC'
    assert ports[0].calls[0]['query'] == context.intent.effective_query
    assert ports[0].calls[0]['num_items'] == 3 and ports[0].calls[0]['strategy'] == 'relevance'


def test_factory_has_no_concrete_agent_import_or_name_branch():
    tree = ast.parse(Path('orchestrator/capability_node_factory.py').read_text(encoding='utf-8'))
    assert not any(isinstance(n, ast.ImportFrom) and n.module and n.module.startswith('agents') for n in ast.walk(tree))
    literals = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    assert not set(NAMES) & literals


@pytest.mark.parametrize('name', ['inventory_check', 'marketing_generation'])
def test_missing_prior_results_fails_without_agent_call(name):
    executor, plan, context, ports = setup()
    raw = asyncio.run(executor.factory.create_node(name)(initial(executor, plan, context)))
    result = executor.factory.validate_state(raw)
    assert result.error.code == 'CAPABILITY_DEPENDENCY_MISSING'
    assert result.completed_steps == ()
    assert all(not p.calls for p in ports)


def test_marketing_missing_inventory_after_product():
    executor, plan, context, ports = setup()
    async def run():
        state = await executor.factory.create_node('product_retrieval')(initial(executor, plan, context))
        return await executor.factory.create_node('marketing_generation')(state)
    result = executor.factory.validate_state(asyncio.run(run()))
    assert result.error.code == 'CAPABILITY_DEPENDENCY_MISSING'
    assert [len(p.calls) for p in ports] == [1, 0, 0]


@pytest.mark.parametrize('bad', [
    {'products': 'wrong'},
    ProductRecResult.model_construct(agent_name='product_rec', success=True, products='wrong', data={}),
])
def test_bad_output_schema_stops_graph(bad):
    result, ports = execute(product=FakePort('product', bad))
    assert result.error.code in {'CAPABILITY_OUTPUT_TYPE_INVALID', 'CAPABILITY_SCHEMA_INVALID'}
    assert result.results['products'].status == 'FAILED' and result.results['products'].payload is None
    assert [len(p.calls) for p in ports] == [1, 0, 0]


def test_unknown_inventory_ids_fail_relation():
    result, ports = execute(inventory=FakePort('inventory', InventoryResult(available_products=['FOREIGN'])))
    assert result.error.code == 'ADAPTER_FOREIGN_INVENTORY_ID'
    assert [len(p.calls) for p in ports] == [1, 1, 0]


def test_unknown_marketing_ids_fail_relation():
    result, ports = execute(marketing=FakePort('marketing', MarketingCopyResult(copies=[
        {'product_id': 'FOREIGN', 'copy': '合成文案'}])))
    assert result.error.code == 'ADAPTER_MARKETING_IDS_MISMATCH'
    assert [len(p.calls) for p in ports] == [1, 1, 1]


def test_product_constraints_reuse_legacy_check():
    bad = ProductRecResult(products=[Product(product_id='EXPENSIVE', name='合成', category='手机', price=6000)])
    result, ports = execute(product=FakePort('product', bad))
    assert result.error.code == 'ADAPTER_PRODUCT_VIOLATES_INTENT'
    assert [len(p.calls) for p in ports] == [1, 0, 0]


def test_empty_products_are_legitimate_complete_result():
    result, ports = execute(product=FakePort('product', ProductRecResult(products=[])))
    assert result.error is None and len(result.completed_steps) == 3
    assert result.results['marketing'].payload['copies'] == []
    assert [len(p.calls) for p in ports] == [1, 1, 1]


@pytest.mark.parametrize('role,expected', [('product', [1, 0, 0]), ('inventory', [1, 1, 0]), ('marketing', [1, 1, 1])])
def test_external_failures_stop_without_retry(role, expected):
    result, ports = execute(**{role: FakePort(role, error=ConnectionError('SENSITIVE_SENTINEL'))})
    assert result.error.code == 'CAPABILITY_EXTERNAL_ERROR'
    assert [len(p.calls) for p in ports] == expected
    assert 'SENSITIVE_SENTINEL' not in result.model_dump_json()


def test_failed_agent_result_does_not_become_empty_success():
    result, ports = execute(product=FakePort('product', ProductRecResult(success=False)))
    assert result.error.code == 'CAPABILITY_AGENT_FAILED'
    assert [len(p.calls) for p in ports] == [1, 0, 0]


def test_program_exception_preserves_cause_and_failure_evidence():
    executor, plan, context, ports = setup(inventory=FakePort('inventory', error=RuntimeError('PRIVATE')))
    with pytest.raises(CapabilityExecutionError) as caught:
        asyncio.run(executor.execute(plan, context=context))
    assert isinstance(caught.value.__cause__, RuntimeError)
    assert caught.value.state.error.code == 'CAPABILITY_PROGRAM_ERROR'
    assert caught.value.state.evidence[-1].status == 'FAILED'
    assert [len(p.calls) for p in ports] == [1, 1, 0]


@pytest.mark.parametrize('names', [(), ('unknown',), ('product_retrieval',),
    ('product_retrieval', 'marketing_generation', 'inventory_check'),
    ('product_retrieval', 'inventory_check', 'inventory_check', 'marketing_generation')])
def test_invalid_plans_rejected_before_calls(names):
    executor, _, _, ports = setup()
    with pytest.raises((ValidationError, ValueError)):
        ExecutionPlanV2.from_snapshot(executor.snapshot, names)
    assert all(not p.calls for p in ports)


def test_order_reference_refused():
    with pytest.raises(ValidationError, match='CAPABILITY_ORDER_FORBIDDEN'):
        CapabilityReference(capability_name='order_create', step_name='ORDER_CREATE', contract_version=1)


def test_wrong_version_hash_contract_refused():
    executor, plan, context, ports = setup()
    for change in ({'registry_version': 'wrong_v2'}, {'manifest_hash': '0' * 64},
                   {'capabilities': (plan.capabilities[0].model_copy(update={'contract_version': 2}), *plan.capabilities[1:])}):
        with pytest.raises(ValidationError):
            ExecutionPlanV2.model_validate({**plan.model_dump(), **change}, context={'snapshot': executor.snapshot})
    assert all(not p.calls for p in ports)


def test_metadata_only_registry_cannot_execute():
    with pytest.raises(ValueError, match='CAPABILITY_BINDING_MISSING'):
        CapabilityGraphExecutor(build_default_registry())


def test_payload_tamper_revalidated_on_read():
    executor, plan, context, _ = setup()
    raw = asyncio.run(executor.factory.create_node('product_retrieval')(initial(executor, plan, context)))
    raw['results']['products']['payload']['products'][0]['price'] = -1
    with pytest.raises(ValidationError):
        executor.factory.validate_state(raw)


def test_evidence_has_no_sensitive_channels_and_private_data_dropped():
    result, _ = execute(product=FakePort('product', ProductRecResult(products=[], data={'raw_response': 'PRIVATE_RAW'})))
    assert 'PRIVATE_RAW' not in result.model_dump_json()
    for record in result.evidence:
        assert set(record.model_dump()) == {'capability_name', 'start', 'end', 'duration_ms', 'status', 'result_key', 'error_code'}
        assert record.duration_ms >= 0 and record.end >= record.start
        assert not {'query', 'prompt', 'memory', 'response', 'payload'} & set(record.model_dump())


def test_payload_cannot_contain_python_objects():
    with pytest.raises(ValidationError):
        CapabilityResultEnvelope(capability_name='product_retrieval', contract_version=1,
            schema_ref=build_default_registry().resolve('product_retrieval').output_schema,
            status='SUCCESS', degraded=False, payload={'object': object()})


def test_legacy_graph_and_v2_use_equal_arguments_and_business_fields():
    from orchestrator.query_graph_executor import QueryGraphExecutor
    from services.query_planner import QueryPlanner
    executor, plan, context, ports = setup()
    legacy_ports = (FakePort('product'), FakePort('inventory'), FakePort('marketing'))
    legacy = QueryGraphExecutor(mode='business', product_agent=legacy_ports[0],
        inventory_agent=legacy_ports[1], marketing_agent=legacy_ports[2])
    async def run():
        old = await legacy.execute(QueryPlanner().plan(context.intent), context=context.workflow)
        new = await executor.execute(plan, context=context)
        return old, new
    old, new = asyncio.run(run())
    assert [p.calls for p in legacy_ports] == [p.calls for p in ports]
    assert old.results['products']['products'] == new.results['products'].payload['products']
    assert old.results['inventory']['available_products'] == new.results['inventory'].payload['available_products']
    assert old.results['inventory']['stock_states'] == new.results['inventory'].payload['stock_states']
    assert old.results['marketing']['copies'] == new.results['marketing'].payload['copies']


def test_context_missing_does_not_execute_product():
    executor, plan, context, ports = setup()
    state = initial(executor, plan, context)
    raw = asyncio.run(executor.factory.create_node('product_retrieval')(
        {**state.model_dump(), 'context': None}))
    assert executor.factory.validate_state(raw).error.code == 'CAPABILITY_CONTEXT_MISSING'
    assert all(not p.calls for p in ports)


def test_missing_marketing_copy_not_silently_filled():
    result, _ = execute(marketing=FakePort('marketing', MarketingCopyResult(copies=[])))
    assert result.error.code == 'ADAPTER_MARKETING_IDS_MISMATCH'


def test_direct_call_after_failed_state_does_not_execute():
    executor, plan, context, ports = setup(product=FakePort('product', error=ConnectionError()))
    async def run():
        state = await executor.factory.create_node('product_retrieval')(initial(executor, plan, context))
        return await executor.factory.create_node('inventory_check')(state)
    result = executor.factory.validate_state(asyncio.run(run()))
    assert result.error.code == 'CAPABILITY_EXTERNAL_ERROR'
    assert [len(p.calls) for p in ports] == [1, 0, 0]


def test_cancel_not_converted_to_success_and_keeps_evidence():
    executor, plan, context, ports = setup(product=FakePort('product', error=asyncio.CancelledError()))
    with pytest.raises(asyncio.CancelledError) as caught:
        asyncio.run(executor.factory.create_node('product_retrieval')(initial(executor, plan, context)))
    assert caught.value.capability_state.evidence[-1].status == 'CANCELLED'
    assert [len(p.calls) for p in ports] == [1, 0, 0]


def test_untrusted_plan_construction_requires_snapshot():
    executor, plan, _, _ = setup()
    with pytest.raises(ValidationError, match='CAPABILITY_SNAPSHOT_REQUIRED'):
        ExecutionPlanV2.model_validate(plan.model_dump())


def test_degraded_result_retains_status_not_raw_error_text():
    result, _ = execute(product=FakePort('product', ProductRecResult(products=[],
        degraded=True, error='PRIVATE_EXCEPTION_SENTINEL')))
    assert result.error is None
    assert result.results['products'].degraded is True
    assert result.results['products'].payload['error'] == 'Agent execution failed or degraded'
    assert 'PRIVATE_EXCEPTION_SENTINEL' not in result.model_dump_json()
