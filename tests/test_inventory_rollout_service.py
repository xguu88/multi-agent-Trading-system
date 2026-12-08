"""Isolated shadow controller: fake agents or real agents with fake dependencies."""
import asyncio
import pytest
from models.schemas import InventoryResult, Product, StockState
from models.inventory_rollout_schemas import InventoryRolloutConfig
from services.inventory_rollout_service import InventoryRolloutService


def result(stock=10, source='database', status='confirmed_in_stock'):
    return InventoryResult(success=True, available_products=['P001'] if stock is not None and stock > 0 else [],
        stock_states={'P001': StockState(stock=stock, source=source, status=status)})


PRODUCTS = [Product(product_id='P001', name='Synthetic', category='test', price=1, stock=500)]


class Agent:
    def __init__(self, response): self.response = response; self.calls = 0
    async def run(self, **kwargs): self.calls += 1; return self.response


@pytest.mark.parametrize('config', [InventoryRolloutConfig(),
    InventoryRolloutConfig(enabled=True, percentage=0), InventoryRolloutConfig(enabled=False, percentage=100)])
def test_disabled_or_zero_keeps_primary_unchanged(config):
    async def run():
        original = result(); primary = Agent(original); shadow = Agent(result(1))
        report = await InventoryRolloutService(primary, shadow, config=config).run(PRODUCTS, sample_key='synthetic')
        assert report.primary is original and shadow.calls == 0
        assert report.outcome == 'DISABLED' and report.comparisons == ()
    asyncio.run(run())


def test_enabled_shadow_match():
    async def run():
        original = result(); primary = Agent(original); shadow = Agent(result())
        report = await InventoryRolloutService(primary, shadow,
            config=InventoryRolloutConfig(enabled=True, percentage=100)).run(PRODUCTS, sample_key='synthetic')
        assert report.primary is original and shadow.calls == 1
        assert report.outcome == 'COMPLETED'
        assert report.comparisons[0].match and report.comparisons[0].mismatch_reason == ()
    asyncio.run(run())


def test_mismatch_never_replaces_primary():
    async def run():
        original = result()
        shadow_result = result(0, 'redis', 'out_of_stock')
        report = await InventoryRolloutService(Agent(original), Agent(shadow_result),
            config=InventoryRolloutConfig(enabled=True, percentage=100)).run(PRODUCTS, sample_key='synthetic')
        assert report.primary is original and report.primary.available_products == ['P001']
        comparison = report.comparisons[0]
        assert not comparison.match
        assert set(comparison.mismatch_reason) == {'STOCK_MISMATCH', 'AVAILABLE_MISMATCH', 'STATUS_MISMATCH', 'SOURCE_MISMATCH'}
    asyncio.run(run())


@pytest.mark.parametrize('both_unknown', [True, False])
def test_unknown_is_not_zero_or_available(both_unknown):
    async def run():
        unknown = result(None, 'unknown', 'unknown')
        primary = unknown if both_unknown else result(0, 'database', 'out_of_stock')
        report = await InventoryRolloutService(Agent(primary), Agent(unknown),
            config=InventoryRolloutConfig(enabled=True, percentage=100)).run(PRODUCTS, sample_key='synthetic')
        comparison = report.comparisons[0]
        assert comparison.match == both_unknown
        assert comparison.shadow.stock is None and not comparison.shadow.available
    asyncio.run(run())


@pytest.mark.parametrize('bucket,selected', [(4999, True), (5000, False)])
def test_percentage_boundary(bucket, selected):
    async def run():
        shadow = Agent(result())
        controller = InventoryRolloutService(Agent(result()), shadow,
            config=InventoryRolloutConfig(enabled=True, percentage=50), bucket_provider=lambda key: bucket)
        report = await controller.run(PRODUCTS, sample_key='synthetic')
        assert report.selected == selected and shadow.calls == int(selected)
    asyncio.run(run())


def test_rollback_cancels_inflight_shadow_and_keeps_primary():
    async def run():
        entered, stopped = asyncio.Event(), asyncio.Event()
        class BlockedAgent(Agent):
            async def run(self, **kwargs):
                self.calls += 1; entered.set()
                try: await asyncio.Event().wait()
                finally: stopped.set()
        original = result(); shadow = BlockedAgent(result())
        controller = InventoryRolloutService(Agent(original), shadow,
            config=InventoryRolloutConfig(enabled=True, percentage=100))
        task = asyncio.create_task(controller.run(PRODUCTS, sample_key='synthetic'))
        await asyncio.wait_for(entered.wait(), 5)
        await controller.rollback()
        report = await asyncio.wait_for(task, 5)
        assert stopped.is_set() and report.primary is original
        assert report.outcome == 'ROLLED_BACK' and report.shadow is None
        assert report.comparisons == ()
        assert (await controller.run(PRODUCTS, sample_key='synthetic')).outcome == 'DISABLED'
        assert shadow.calls == 1
    asyncio.run(run())


def test_rollback_during_primary_prevents_shadow_start():
    async def run():
        entered, release = asyncio.Event(), asyncio.Event()
        original = result()
        class BlockedPrimary(Agent):
            async def run(self, **kwargs): entered.set(); await release.wait(); return original
        shadow = Agent(result())
        controller = InventoryRolloutService(BlockedPrimary(original), shadow,
            config=InventoryRolloutConfig(enabled=True, percentage=100))
        task = asyncio.create_task(controller.run(PRODUCTS, sample_key='synthetic'))
        await asyncio.wait_for(entered.wait(), 5); await controller.rollback(); release.set()
        report = await asyncio.wait_for(task, 5)
        assert report.primary is original and report.outcome == 'ROLLED_BACK' and shadow.calls == 0
    asyncio.run(run())


def test_shadow_error_does_not_leak_or_destroy_primary(capsys):
    async def run():
        class Broken(Agent):
            async def run(self, **kwargs): raise RuntimeError('PRIVATE_SHADOW_SENTINEL')
        original = result()
        report = await InventoryRolloutService(Agent(original), Broken(result()),
            config=InventoryRolloutConfig(enabled=True, percentage=100)).run(PRODUCTS, sample_key='PRIVATE_SAMPLE_SENTINEL')
        assert report.primary is original and report.outcome == 'SHADOW_ERROR'
        assert report.error_type == 'RuntimeError' and not report.comparisons
    asyncio.run(run())
    captured = capsys.readouterr()
    assert 'PRIVATE_SHADOW_SENTINEL' not in captured.out + captured.err
    assert 'PRIVATE_SAMPLE_SENTINEL' not in captured.out + captured.err


def test_shadow_timeout_keeps_primary():
    async def run():
        class Hanging(Agent):
            async def run(self, **kwargs): await asyncio.Event().wait()
        original = result()
        report = await InventoryRolloutService(Agent(original), Hanging(result()),
            config=InventoryRolloutConfig(enabled=True, percentage=100, shadow_timeout_ms=1)).run(PRODUCTS, sample_key='synthetic')
        assert report.primary is original and report.outcome == 'SHADOW_TIMEOUT'
    asyncio.run(run())


def test_caller_cancellation_is_not_mistaken_for_rollback():
    async def run():
        entered = asyncio.Event()
        class Hanging(Agent):
            async def run(self, **kwargs): entered.set(); await asyncio.Event().wait()
        controller = InventoryRolloutService(Agent(result()), Hanging(result()),
            config=InventoryRolloutConfig(enabled=True, percentage=100))
        task = asyncio.create_task(controller.run(PRODUCTS, sample_key='synthetic'))
        await asyncio.wait_for(entered.wait(), 5); task.cancel()
        with pytest.raises(asyncio.CancelledError): await task
    asyncio.run(run())


def test_real_agents_with_temp_sqlite_and_mock_mcp(tmp_path):
    from agents.inventory_agent import InventoryAgent
    from services.inventory_query_service import InventoryQueryService, InventoryPolicyQueryService
    from services.inventory_read_policy import InventoryReadPolicyService
    from services.redis_inventory_v2 import RedisInventoryV2Service
    from tests.test_inventory_outbox_repository import setup
    from tests.test_inventory_redis_v2_protocol import FakeRedis
    class MCP:
        async def call_tool(self, name, arguments):
            assert name == 'get_inventory_batch_stock'
            return {'stocks': {'P001': 10}, 'sources': {'P001': 'database'}}
    class NoLegacyRedis:
        async def get_batch_stock(self, ids): raise AssertionError('unexpected v1 fallback')
    async def run():
        db = await setup(tmp_path)
        try:
            old_query = InventoryQueryService(mcp_client=MCP(), redis_service=NoLegacyRedis(), mcp_enabled=True)
            new_query = InventoryPolicyQueryService(InventoryReadPolicyService(db, RedisInventoryV2Service(FakeRedis())))
            controller = InventoryRolloutService(InventoryAgent(inventory_query_service=old_query),
                InventoryAgent(inventory_query_service=new_query), config=InventoryRolloutConfig(enabled=True, percentage=100))
            report = await controller.run(PRODUCTS, sample_key='synthetic')
            assert report.primary.success and report.shadow.success and report.comparisons[0].match
            assert (await db.get_inventory('P001')).stock == 10
        finally: await db.close()
    asyncio.run(run())


def test_dynamic_enable_then_rollback():
    async def run():
        original = result(); shadow = Agent(result())
        controller = InventoryRolloutService(Agent(original), shadow)
        assert (await controller.run(PRODUCTS, sample_key='synthetic')).outcome == 'DISABLED'
        await controller.set_config(InventoryRolloutConfig(enabled=True, percentage=100))
        report = await controller.run(PRODUCTS, sample_key='synthetic')
        assert report.outcome == 'COMPLETED' and report.control_revision == 1
        await controller.rollback()
        assert controller.config.enabled is False and controller.config.percentage == 0
        assert (await controller.run(PRODUCTS, sample_key='synthetic')).primary is original
        assert shadow.calls == 1
    asyncio.run(run())


@pytest.mark.parametrize('primary_failed', [True, False])
def test_failed_agent_not_recorded_as_match(primary_failed):
    async def run():
        failed = InventoryResult(success=False, error_code='SYNTHETIC_FAILED')
        primary = Agent(failed if primary_failed else result())
        shadow = Agent(result() if primary_failed else failed)
        report = await InventoryRolloutService(primary, shadow,
            config=InventoryRolloutConfig(enabled=True, percentage=100)).run(PRODUCTS, sample_key='synthetic')
        assert report.outcome == ('PRIMARY_FAILED' if primary_failed else 'SHADOW_FAILED')
        assert report.comparisons == () and shadow.calls == (0 if primary_failed else 1)
        assert report.primary is primary.response
    asyncio.run(run())


def test_both_missing_are_not_a_false_match():
    async def run():
        report = await InventoryRolloutService(Agent(InventoryResult(success=True)), Agent(InventoryResult(success=True)),
            config=InventoryRolloutConfig(enabled=True, percentage=100)).run(PRODUCTS, sample_key='synthetic')
        comparison = report.comparisons[0]
        assert not comparison.match
        assert comparison.mismatch_reason == ('PRIMARY_RESULT_MISSING', 'SHADOW_RESULT_MISSING')
    asyncio.run(run())


def test_shadow_input_mutation_does_not_mutate_primary_input():
    async def run():
        original = result(); products = [p.model_copy(deep=True) for p in PRODUCTS]
        class MutatingShadow(Agent):
            async def run(self, **kwargs):
                kwargs['products'][0].stock = 0
                kwargs['products'][0].tags.append('synthetic-shadow-tag')
                return self.response
        report = await InventoryRolloutService(Agent(original), MutatingShadow(result()),
            config=InventoryRolloutConfig(enabled=True, percentage=100)).run(products, sample_key='synthetic')
        assert products[0].stock == 500 and 'synthetic-shadow-tag' not in products[0].tags
        assert report.primary is original
    asyncio.run(run())


@pytest.mark.parametrize('payload', [{'enabled': 'true'}, {'percentage': 101},
                                    {'percentage': -1}, {'percentage': True}])
def test_config_strict_and_bounded(payload):
    from pydantic import ValidationError
    with pytest.raises(ValidationError): InventoryRolloutConfig(**payload)
