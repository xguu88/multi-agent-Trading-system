"""Offline, deterministic order cancellation and durable receipt regressions."""
import asyncio
from types import SimpleNamespace

import pytest
from services.database import DatabaseService
from services.order_service import OrderService
from services.mcp_client import MCPClient
from models.schemas import Product


class Sync:
    def __init__(self, succeeds=True):
        self.calls = []
        self.succeeds = succeeds

    async def sync_product_stock(self, pid, stock):
        self.calls.append((pid, stock))
        return self.succeeds


class BlockingClient:
    def __init__(self):
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.executed = asyncio.Event()
        self.calls = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def call_tool(self, name, arguments, **kwargs):
        self.calls.append(name)
        self.entered.set()
        await self.release.wait()
        self.executed.set()
        payload = {'status': 'ok'} if name == 'health_check' else {
            'order_id': 'ORDTEST', 'status': 'SUCCESS', 'product_id': 'P001', 'quantity': 1}
        return SimpleNamespace(is_error=False, structured_content=payload, content=[])


def args():
    return dict(user_id='U001', product_id='P001', quantity=1, idempotency_key='request-001')


@pytest.mark.parametrize('cancel', [False, True])
def test_queued_order_never_executes_after_timeout_or_cancel(monkeypatch, cancel):
    async def run():
        fake = BlockingClient()
        monkeypatch.setattr('services.mcp_client.Client', lambda *a, **k: fake)
        client = MCPClient(enabled=True, timeout=.03, server=object())
        readonly = asyncio.create_task(client.call_tool('health_check', {}))
        await fake.entered.wait()
        order = asyncio.create_task(client.call_tool('place_order', args()))
        # Yield until enqueued, not an arbitrary timing delay.
        while client._queue.empty() and not order.done():
            await asyncio.sleep(0)
        if cancel:
            order.cancel()
            with pytest.raises(asyncio.CancelledError):
                await order
        else:
            result = await order
            assert result is not None and result['status'] == 'NOT_EXECUTED'
        fake.release.set()
        await readonly
        await client.close()
        assert fake.calls == ['health_check']
    asyncio.run(run())


def test_started_timeout_is_unknown_not_failed(monkeypatch):
    async def run():
        fake = BlockingClient()
        monkeypatch.setattr('services.mcp_client.Client', lambda *a, **k: fake)
        client = MCPClient(enabled=True, timeout=.03, server=object())
        task = asyncio.create_task(client.call_tool('place_order', args()))
        await fake.entered.wait()
        result = await task
        fake.release.set()
        await fake.executed.wait()
        await client.close()
        assert result is not None and result['status'] == 'UNKNOWN'
        assert fake.calls == ['place_order']
    asyncio.run(run())


def test_same_request_commits_once(tmp_path):
    async def run():
        db = DatabaseService('sqlite+aiosqlite:///' + str(tmp_path / 'orders.db'))
        try:
            await db.create_tables(include_inventory_outbox=True)
            await db.seed_products([Product(product_id='P001', name='Synthetic', category='test', price=1, stock=10)], allow_demo_seed=True)
            sync = Sync()
            service = OrderService(db, sync)
            first = await service.create_order(**args())
            second = await service.create_order(**args())
            assert first == second and first['status'] == 'SUCCESS'
            assert (await db.get_inventory('P001')).stock == 9
            assert len(sync.calls) == 0
        finally:
            await db.close()
    asyncio.run(run())


async def seeded(tmp_path, stock=10):
    db = DatabaseService('sqlite+aiosqlite:///' + str(tmp_path / 'isolated.db'))
    await db.create_tables(include_inventory_outbox=True)
    await db.seed_products([Product(product_id='P001', name='Synthetic', category='test', price=1, stock=stock)], allow_demo_seed=True)
    return db


@pytest.mark.parametrize('mode', ['same', 'different-key', 'different-user', 'quantity-conflict', 'product-conflict'])
def test_receipt_scope_and_conflict(tmp_path, mode):
    async def run():
        db = await seeded(tmp_path)
        try:
            sync = Sync()
            service = OrderService(db, sync)
            first = await service.create_order(**args())
            second_args = args()
            if mode == 'different-key': second_args['idempotency_key'] = 'another'
            if mode == 'different-user': second_args['user_id'] = 'U002'
            if mode == 'quantity-conflict': second_args['quantity'] = 2
            if mode == 'product-conflict': second_args['product_id'] = 'P002'
            second = await service.create_order(**second_args)
            if 'conflict' in mode:
                assert second['status'] == 'NOT_EXECUTED' and second['error_code'] == 'IDEMPOTENCY_CONFLICT'
            elif mode == 'same':
                assert first == second
            else:
                assert first['order_id'] != second['order_id'] and second['status'] == 'SUCCESS'
            assert (await db.get_inventory('P001')).stock == (8 if mode in {'different-key', 'different-user'} else 9)
        finally: await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('same_key', [True, False])
def test_two_independent_engines_concurrent_no_duplicates_or_oversell(tmp_path, same_key):
    async def run():
        db = await seeded(tmp_path, stock=1)
        other = DatabaseService(str(db.engine.url))
        try:
            a, b = OrderService(db, Sync()), OrderService(other, Sync())
            second = args()
            if not same_key: second['idempotency_key'] = 'another'
            first_result, second_result = await asyncio.gather(a.create_order(**args()), b.create_order(**second))
            if same_key:
                assert first_result == second_result and first_result['status'] == 'SUCCESS'
            else:
                assert sorted([first_result['status'], second_result['status']]) == ['FAILED', 'SUCCESS']
            assert (await db.get_inventory('P001')).stock == 0
            from sqlalchemy import func, select
            from models.order_models import OrderModel
            async with db.session_factory() as session:
                assert await session.scalar(select(func.count()).select_from(OrderModel)) == 1
        finally:
            await other.close()
            await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('ack_lost', [True, False])
def test_commit_fault_is_unknown_and_safe_same_key_recovery(tmp_path, ack_lost):
    from sqlalchemy.exc import SQLAlchemyError
    async def run():
        db = await seeded(tmp_path)
        try:
            service = OrderService(db, Sync())
            commit = service._commit
            async def fault(session):
                if ack_lost: await commit(session)
                raise SQLAlchemyError('synthetic commit fault')
            service._commit = fault
            assert (await service.create_order(**args()))['status'] == 'UNKNOWN'
            status = await service.get_order_status('U001', 'request-001')
            assert status['status'] == ('SUCCESS' if ack_lost else 'NOT_FOUND')
            service._commit = commit
            recovery = await service.create_order(**args())
            assert recovery['status'] == 'SUCCESS'
            assert (await db.get_inventory('P001')).stock == 9
            assert (await service.create_order(**args())) == recovery
        finally: await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('failure', ['redis', 'missing', 'stock'])
def test_failed_receipt_is_durable_and_not_reexecuted(tmp_path, failure):
    async def run():
        db = await seeded(tmp_path, stock=0 if failure == 'stock' else 10)
        try:
            sync = Sync(succeeds=failure != 'redis')
            service = OrderService(db, sync)
            request = args()
            if failure == 'missing': request['product_id'] = 'MISSING'
            first = await service.create_order(**request)
            assert first['status'] == ('SUCCESS' if failure == 'redis' else 'FAILED')
            calls = len(sync.calls)
            recreated = OrderService(db, sync)
            assert await recreated.create_order(**request) == first
            assert len(sync.calls) == calls
            assert (await db.get_inventory('P001')).stock == (0 if failure == 'stock' else 9 if failure == 'redis' else 10)
        finally: await db.close()
    asyncio.run(run())


def test_migration_append_only_preserves_existing_orders(tmp_path):
    from models.order_models import OrderReceiptModel, OrderModel
    from scripts.migrate_order_idempotency import migrate
    from sqlalchemy import select
    async def run():
        db = await seeded(tmp_path)
        try:
            async with db.session_factory() as session:
                session.add(OrderModel(order_id='LEGACY', user_id='U001', product_id='P001', quantity=1, status='SUCCESS'))
                await session.commit()
            async with db.engine.begin() as conn:
                await conn.run_sync(lambda c: OrderReceiptModel.__table__.drop(c))
            service = OrderService(db, Sync())
            assert (await service.create_order(**args()))['error_code'] == 'ORDER_MIGRATION_REQUIRED'
            await migrate(db)
            await migrate(db)
            async with db.session_factory() as session:
                assert await session.scalar(select(OrderModel.order_id)) == 'LEGACY'
            assert (await db.get_inventory('P001')).stock == 10
        finally: await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('key', [None, '', 'bad key', 'x' * 129])
def test_service_rejects_missing_or_invalid_key_before_side_effects(tmp_path, key):
    async def run():
        db = await seeded(tmp_path)
        try:
            sync = Sync()
            result = await OrderService(db, sync).create_order('U001', 'P001', 1, key)
            assert result['status'] == 'NOT_EXECUTED' and not sync.calls
            assert (await db.get_inventory('P001')).stock == 10
        finally: await db.close()
    asyncio.run(run())


def test_queued_normal_executes_and_result_stays_correlated(monkeypatch):
    async def run():
        fake = BlockingClient()
        monkeypatch.setattr('services.mcp_client.Client', lambda *a, **k: fake)
        client = MCPClient(enabled=True, timeout=1, server=object())
        readonly = asyncio.create_task(client.call_tool('health_check', {}))
        await fake.entered.wait()
        order = asyncio.create_task(client.call_tool('place_order', args()))
        while client._queue.empty(): await asyncio.sleep(0)
        fake.release.set()
        assert await readonly == {'status': 'ok'}
        assert (await order)['order_id'] == 'ORDTEST'
        assert client.start_count == 1 and fake.calls == ['health_check', 'place_order']
        await client.close()
    asyncio.run(run())


def test_started_cancel_does_not_claim_rollback(monkeypatch):
    async def run():
        fake = BlockingClient()
        monkeypatch.setattr('services.mcp_client.Client', lambda *a, **k: fake)
        client = MCPClient(enabled=True, timeout=1, server=object())
        task = asyncio.create_task(client.call_tool('place_order', args()))
        await fake.entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError): await task
        fake.release.set()
        await fake.executed.wait()
        await client.close()
        assert fake.calls == ['place_order']
    asyncio.run(run())


def test_broken_pipe_order_not_replayed(monkeypatch):
    async def run():
        fake = BlockingClient()
        async def fail(name, arguments, **kwargs):
            fake.calls.append(name)
            raise BrokenPipeError('synthetic')
        fake.call_tool = fail
        monkeypatch.setattr('services.mcp_client.Client', lambda *a, **k: fake)
        client = MCPClient(enabled=True, timeout=1, server=object())
        assert (await client.call_tool('place_order', args()))['status'] == 'UNKNOWN'
        assert fake.calls == ['place_order'] and client.start_count == 1
        await client.close()
    asyncio.run(run())


def test_sdk_publishes_required_key_and_status_tool():
    from mcp import Client
    from mcp_server.server import mcp
    async def run():
        async with Client(mcp) as client:
            tools = {t.name: t for t in (await client.list_tools()).tools}
            assert 'idempotency_key' in tools['place_order'].input_schema['required']
            assert 'get_order_status' in tools
    asyncio.run(run())


@pytest.mark.parametrize('succeeds', [True, False])
def test_started_timeout_eventual_database_outcome_can_be_queried(tmp_path, monkeypatch, succeeds):
    async def run():
        db = await seeded(tmp_path)
        service = OrderService(db, Sync(succeeds))
        fake = BlockingClient()
        completed = asyncio.Event()
        async def call(name, arguments, **kwargs):
            fake.calls.append(name)
            fake.entered.set()
            await fake.release.wait()
            result = await service.create_order(**arguments)
            completed.set()
            return SimpleNamespace(is_error=False, structured_content=result, content=[])
        fake.call_tool = call
        monkeypatch.setattr('services.mcp_client.Client', lambda *a, **k: fake)
        client = MCPClient(enabled=True, timeout=.03, server=object())
        try:
            task = asyncio.create_task(client.call_tool('place_order', args()))
            await fake.entered.wait()
            assert (await task)['status'] == 'UNKNOWN'
            assert (await service.get_order_status('U001', 'request-001'))['status'] == 'NOT_FOUND'
            fake.release.set()
            await completed.wait()
            status = await service.get_order_status('U001', 'request-001')
            assert status['status'] == 'SUCCESS'
            assert (await service.get_order_status('U002', 'request-001'))['status'] == 'NOT_FOUND'
            assert (await service.create_order(**args())) == status['order']
            assert (await db.get_inventory('P001')).stock == 9
        finally:
            fake.release.set()
            await client.close()
            await db.close()
    asyncio.run(run())


def test_agent_sdk_tool_service_key_propagates_without_replay(tmp_path, monkeypatch):
    from mcp_server.server import mcp
    from agents.order_agent import OrderAgent
    async def run():
        db = await seeded(tmp_path)
        sync = Sync()
        service = OrderService(db, sync)
        monkeypatch.setattr('mcp_server.order_tools.OrderService', lambda: service)
        client = MCPClient(enabled=True, timeout=1, server=mcp)
        try:
            agent = OrderAgent(client)
            first = await agent.run(**args())
            second = await agent.run(**args())
            assert first.success and second.success and first.order == second.order
            status = await agent.get_status('U001', 'request-001')
            assert status.status == 'SUCCESS' and status.order.order_id == first.order['order_id']
            assert (await db.get_inventory('P001')).stock == 9 and len(sync.calls) == 0
            assert client.start_count == 1
        finally:
            await client.close()
            await db.close()
    asyncio.run(run())


def test_unknown_order_public_dto_is_safe_and_graph_node_propagates_key(monkeypatch):
    from agents.order_agent import OrderAgentResult
    from models.schemas import RecommendationResponse
    import orchestrator.graph as graph
    calls = []
    class Agent:
        async def run(self, **kwargs):
            calls.append(kwargs)
            return OrderAgentResult(success=False, degraded=True, error_code='ORDER_OUTCOME_UNKNOWN',
                order={'status': 'UNKNOWN', 'product_id': 'P001', 'quantity': 1,
                       'idempotency_key': 'INTERNAL_KEY_SENTINEL', 'debug': 'INTERNAL_DEBUG_SENTINEL'})
    monkeypatch.setattr(graph, 'order_agent', Agent())
    state = {'user_id': 'U001', 'agent_results': {}, 'order_request': {
        'confirm': True, 'product_id': 'P001', 'quantity': 1, 'idempotency_key': 'request-001'}}
    result = asyncio.run(graph.order_node(state))
    response = RecommendationResponse(request_id='offline', user_id='U001', agent_results=result['agent_results'])
    payload = response.model_dump_json()
    assert 'UNKNOWN' in payload and 'INTERNAL_KEY_SENTINEL' not in payload and 'INTERNAL_DEBUG_SENTINEL' not in payload
    assert calls[0]['order_request']['idempotency_key'] == 'request-001'


@pytest.mark.parametrize('payload', [
    {'status': 'SUCCESS'},
    {'status': 'FAILED', 'order': {'status': 'SUCCESS', 'order_id': 'O', 'product_id': 'P001', 'quantity': 1}},
    {'status': 'NOT_FOUND', 'order': {'status': 'SUCCESS', 'order_id': 'O', 'product_id': 'P001', 'quantity': 1}},
])
def test_status_schema_rejects_inconsistent_committed_receipts(payload):
    from pydantic import ValidationError
    from models.tool_schemas import OrderStatusResponse
    with pytest.raises(ValidationError):
        OrderStatusResponse.model_validate(payload)


@pytest.mark.parametrize('case', ['missing-auth', 'own', 'foreign', 'missing-key', 'unknown', 'conflict', 'query-owner'])
def test_http_authenticated_key_and_unknown_boundaries(monkeypatch, case):
    import hashlib, json
    from datetime import datetime, timedelta, timezone
    from fastapi.testclient import TestClient
    from pydantic import SecretStr
    from services import authentication as auth
    import main
    from routers.orders import get_order_agent
    token = 'synthetic-token-for-offline-order-boundary-' + 'a' * 32
    registry = [{'user_id': 'U001', 'roles': ['user'], 'token_sha256': hashlib.sha256(token.encode()).hexdigest(),
                 'expires_at': (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()}]
    monkeypatch.setattr(auth, 'get_settings', lambda: SimpleNamespace(auth_credentials=SecretStr(json.dumps(registry))))
    calls = []
    class Agent:
        async def run(self, **kwargs):
            calls.append(kwargs)
            state = 'UNKNOWN' if case == 'unknown' else 'NOT_EXECUTED' if case == 'conflict' else 'SUCCESS'
            code = 'ORDER_OUTCOME_UNKNOWN' if case == 'unknown' else 'IDEMPOTENCY_CONFLICT' if case == 'conflict' else None
            return SimpleNamespace(success=state == 'SUCCESS', error_code=code, error=None,
                order=dict(order_id='ORDSAFE', product_id='P001', quantity=1, status=state))
        async def get_status(self, user_id, idempotency_key):
            calls.append((user_id, idempotency_key))
            from models.tool_schemas import OrderStatusResponse
            return OrderStatusResponse(status='NOT_FOUND')
    previous = dict(main.app.dependency_overrides)
    main.app.dependency_overrides[get_order_agent] = lambda: Agent()
    try:
        client = TestClient(main.app)
        headers = {'Idempotency-Key': 'shared'}
        if case != 'missing-auth': headers['Authorization'] = 'Bearer ' + token
        if case == 'missing-key': headers.pop('Idempotency-Key')
        if case == 'query-owner':
            response = client.get('/api/v1/orders/status', headers=headers)
            assert response.status_code == 200 and calls == [('U001', 'shared')]
            return
        payload = dict(user_id='U002' if case == 'foreign' else 'U001', product_id='P001', quantity=1)
        response = client.post('/api/v1/orders', json=payload, headers=headers)
        expected = {'missing-auth': 401, 'own': 200, 'foreign': 403, 'missing-key': 422, 'unknown': 202, 'conflict': 409}[case]
        assert response.status_code == expected
        if case in {'missing-auth', 'foreign', 'missing-key'}: assert not calls
        else: assert calls[0]['idempotency_key'] == 'shared'
        if case == 'unknown': assert response.json()['status'] == 'UNKNOWN'
    finally:
        main.app.dependency_overrides.clear()
        main.app.dependency_overrides.update(previous)
