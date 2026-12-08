"""Audit only: temporary SQLite, real services, deterministic fake transport.

Strict xfails document currently unfulfilled cache-consistency guarantees. Run
--runxfail to observe the actual failing invariants. No production patch here.
"""
import asyncio
import json
import time
from types import SimpleNamespace

import pytest
from sqlalchemy import event, func, select
from sqlalchemy.exc import SQLAlchemyError

from agents.inventory_agent import InventoryAgent
from mcp_server.inventory_tools import get_inventory_batch_stock
from models.order_models import OrderModel, OrderReceiptModel
from models.schemas import Product
from services.database import DatabaseService
from services.inventory_query_service import InventoryQueryService
from services.inventory_sync import InventorySyncService
from services.mcp_client import MCPClient
from services.order_service import OrderService
from services.redis_inventory import RedisInventoryService


class FakeRedis:
    def __init__(self):
        self.values = {"inventory:P001": 2, "inventory:P002": 2}
        self.writes = []
        self.mode = "ok"
        self.delay = 0
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.block = False
        self.pipeline_entered = asyncio.Event()
        self.pipeline_release = asyncio.Event()
        self.block_pipeline = False
        self.timings = []

    async def set(self, key, value):
        start = time.perf_counter()
        self.entered.set()
        if self.block:
            await self.release.wait()
        if self.delay:
            await asyncio.sleep(self.delay)  # Controlled latency, never race ordering.
        if self.mode != "before":
            self.values[key] = value
            self.writes.append((key, value))
        self.timings.append((time.perf_counter() - start) * 1000)
        if self.mode in {"before", "after"}:
            raise TimeoutError("synthetic acknowledgement loss")
        return True

    async def get(self, key):
        if self.mode == "before":
            raise TimeoutError("synthetic unavailable")
        return self.values.get(key)

    def pipeline(self, transaction=True):
        owner = self
        class Pipeline:
            def __init__(self):
                self.commands = []
            def set(self, key, value):
                self.commands.append(("set", key, value))
                return self
            def get(self, key):
                self.commands.append(("get", key, None))
                return self
            async def execute(self):
                owner.pipeline_entered.set()
                if owner.block_pipeline:
                    await owner.pipeline_release.wait()
                if owner.mode == "before":
                    raise TimeoutError("synthetic pipeline unavailable")
                values = []
                for op, key, value in self.commands:
                    if op == "set":
                        owner.values[key] = value
                        owner.writes.append((key, value))
                        values.append(True)
                    else:
                        values.append(owner.values.get(key))
                return values
        return Pipeline()


async def database(tmp_path):
    db = DatabaseService("sqlite+aiosqlite:///" + (tmp_path / "consistency.sqlite").as_posix())
    await db.create_tables(include_inventory_outbox=True)
    await db.seed_products([Product(product_id=pid, name="Synthetic", category="test",
                                  price=1, stock=2) for pid in ("P001", "P002")],
                           allow_demo_seed=True)
    return db


def order(key="request-a", pid="P001"):
    return dict(user_id="synthetic-user", product_id=pid, quantity=1, idempotency_key=key)


async def snapshot(db):
    async with db.session_factory() as session:
        return {"stock": (await db.get_inventory("P001")).stock,
                "orders": await session.scalar(select(func.count()).select_from(OrderModel)),
                "receipts": [r.status for r in (await session.scalars(select(OrderReceiptModel))).all()]}


def test_commit_failure_cache_equals_authority(tmp_path):
    async def run():
        db = await database(tmp_path)
        try:
            cache = FakeRedis()
            service = OrderService(db, InventorySyncService(redis_client=cache, database_service=db))
            async def fail(session):
                raise SQLAlchemyError("synthetic precommit failure")
            service._commit = fail
            result = await service.create_order(**order())
            assert result["status"] == "UNKNOWN"
            assert await snapshot(db) == {"stock": 2, "orders": 0, "receipts": []}
            assert cache.values["inventory:P001"] == 2
        finally:
            await db.close()
    asyncio.run(run())


@pytest.mark.xfail(strict=True, reason="AUDIT-B: SET-applied timeout yields FAILED receipt and stale cache")
def test_applied_set_ack_lost_cache_equals_authority(tmp_path):
    async def run():
        db = await database(tmp_path)
        try:
            cache = FakeRedis()
            cache.mode = "after"
            service = OrderService(db, InventorySyncService(redis_client=cache, database_service=db))
            result = await service.create_order(**order())
            assert result["status"] == "FAILED" and result["error_code"] == "ORDER_CACHE_SYNC_FAILED"
            assert await snapshot(db) == {"stock": 2, "orders": 0, "receipts": ["FAILED"]}
            assert await service.create_order(**order()) == result
            assert len(cache.writes) == 1  # Durable failure replay does not repair Redis.
            assert cache.values["inventory:P001"] == 2
        finally:
            await db.close()
    asyncio.run(run())


def test_redis_unavailable_does_not_enter_order_transaction(tmp_path):
    async def run():
        db = await database(tmp_path)
        try:
            cache = FakeRedis()
            cache.mode = "before"
            result = await OrderService(db, InventorySyncService(redis_client=cache, database_service=db)).create_order(**order())
            assert result["status"] == "SUCCESS"
            assert await snapshot(db) == {"stock": 1, "orders": 1, "receipts": ["SUCCESS"]}
            assert cache.values["inventory:P001"] == 2
        finally:
            await db.close()
    asyncio.run(run())


@pytest.mark.parametrize("boundary", ["precommit", "postcommit"])
def test_cancellation_boundary_is_not_real_process_crash(tmp_path, boundary):
    async def run():
        db = await database(tmp_path)
        try:
            cache = FakeRedis()
            service = OrderService(db, InventorySyncService(redis_client=cache, database_service=db))
            commit = service._commit
            async def interrupt(session):
                if boundary == "postcommit":
                    await commit(session)
                raise asyncio.CancelledError()
            service._commit = interrupt
            with pytest.raises(asyncio.CancelledError):
                await service.create_order(**order())
            state = await snapshot(db)
            assert state == ({"stock": 2, "orders": 0, "receipts": []} if boundary == "precommit"
                             else {"stock": 1, "orders": 1, "receipts": ["SUCCESS"]})
            assert cache.values["inventory:P001"] == 2
            status = await service.get_order_status("synthetic-user", "request-a")
            assert status["status"] == ("NOT_FOUND" if boundary == "precommit" else "SUCCESS")
            # No compensation method/path exists; nothing later rewrites old stock.
            assert cache.writes == []
        finally:
            await db.close()
    asyncio.run(run())


def test_mcp_response_lost_after_commit_recovers_same_receipt(tmp_path, monkeypatch):
    async def run():
        db = await database(tmp_path)
        client = None
        try:
            cache = FakeRedis()
            service = OrderService(db, InventorySyncService(redis_client=cache, database_service=db))
            class Transport:
                calls = 0
                async def __aenter__(self): return self
                async def __aexit__(self, *args): pass
                async def call_tool(self, name, args, **kwargs):
                    if name == "get_order_status":
                        payload = await service.get_order_status(**args)
                    else:
                        payload = await service.create_order(**args)
                        self.calls += 1
                        if self.calls == 1:
                            raise BrokenPipeError("synthetic postcommit lost response")
                    return SimpleNamespace(is_error=False, structured_content=payload, content=[])
            transport = Transport()
            monkeypatch.setattr("services.mcp_client.Client", lambda *a, **k: transport)
            client = MCPClient(enabled=True, server=object(), timeout=2)
            first = await client.call_tool("place_order", order())
            assert first["status"] == "UNKNOWN" and transport.calls == 1
            status = await client.call_tool("get_order_status", dict(user_id="synthetic-user", idempotency_key="request-a"))
            repeated = await client.call_tool("place_order", order())
            assert status["status"] == repeated["status"] == "SUCCESS"
            assert status["order"]["order_id"] == repeated["order_id"]
            assert await snapshot(db) == {"stock": 1, "orders": 1, "receipts": ["SUCCESS"]}
            assert cache.values["inventory:P001"] == 2 and cache.writes == []
        finally:
            if client: await client.close()
            await db.close()
    asyncio.run(run())


@pytest.mark.parametrize("pid", ["P001", "P002"])
def test_sqlite_writer_blocks_same_and_different_product(tmp_path, pid):
    async def run():
        db = await database(tmp_path)
        other = DatabaseService(str(db.engine.url))
        try:
            cache = FakeRedis()
            cache.block = True
            a = OrderService(db, InventorySyncService(redis_client=cache, database_service=db))
            b = OrderService(other, InventorySyncService(redis_client=cache, database_service=other))
            attempted, acquired = asyncio.Event(), asyncio.Event()
            @event.listens_for(other.engine.sync_engine, "before_cursor_execute")
            def before(c, cursor, statement, params, context, many):
                if statement == "BEGIN IMMEDIATE": attempted.set()
            @event.listens_for(other.engine.sync_engine, "after_cursor_execute")
            def after(c, cursor, statement, params, context, many):
                if statement == "BEGIN IMMEDIATE": acquired.set()
            commit = a._commit
            async def hold_sqlite_commit(session):
                cache.entered.set()
                await cache.release.wait()
                await commit(session)
            a._commit = hold_sqlite_commit
            first = asyncio.create_task(a.create_order(**order()))
            await cache.entered.wait()
            second = asyncio.create_task(b.create_order(**order("request-b", pid)))
            await attempted.wait()
            assert not acquired.is_set() and not second.done()
            cache.release.set()
            results = await asyncio.gather(first, second)
            assert all(r["status"] == "SUCCESS" for r in results)
            assert acquired.is_set()
            assert (await db.get_inventory("P001")).stock == (0 if pid == "P001" else 1)
            assert cache.values["inventory:P001"] == 2 and cache.writes == []
            assert (await snapshot(db))["orders"] == 2
        finally:
            await other.close()
            await db.close()
    asyncio.run(run())


def test_failed_order_has_no_old_stock_compensation_to_overwrite_next_order(tmp_path):
    async def run():
        db = await database(tmp_path)
        other = DatabaseService(str(db.engine.url))
        try:
            cache = FakeRedis()
            service = OrderService(db, InventorySyncService(redis_client=cache, database_service=db))
            async def fail(session): raise SQLAlchemyError("synthetic commit rejection")
            service._commit = fail
            assert (await service.create_order(**order()))["status"] == "UNKNOWN"
            next_service = OrderService(other, InventorySyncService(redis_client=cache, database_service=other))
            assert (await next_service.create_order(**order("request-b")))["status"] == "SUCCESS"
            assert cache.writes == []
            assert (await snapshot(db))["stock"] == 1 and cache.values["inventory:P001"] == 2
        finally:
            await other.close()
            await db.close()
    asyncio.run(run())


@pytest.mark.xfail(strict=True, reason="AUDIT-F: stale full-sync snapshot overwrites later order commit")
def test_full_sync_does_not_overwrite_newer_order(tmp_path):
    async def run():
        db = await database(tmp_path)
        try:
            cache = FakeRedis()
            cache.block_pipeline = True
            sync = InventorySyncService(redis_client=cache, database_service=db)
            old_sync = asyncio.create_task(sync.sync_all_products())
            await cache.pipeline_entered.wait()  # Database snapshot already read.
            result = await OrderService(db, sync).create_order(**order())
            assert result["status"] == "SUCCESS" and cache.values["inventory:P001"] == 1
            cache.pipeline_release.set()
            assert await old_sync == 2
            assert (await snapshot(db))["stock"] == 1
            assert cache.values["inventory:P001"] == 1
        finally:
            await db.close()
    asyncio.run(run())


@pytest.mark.parametrize("cache_state", ["missing", "stale", "unavailable"])
def test_tool_database_fallback_only_when_cache_is_missing(tmp_path, cache_state):
    async def run():
        db = await database(tmp_path)
        try:
            cache = FakeRedis()
            if cache_state == "missing": cache.values.clear()
            if cache_state == "stale": cache.values["inventory:P001"] = 100
            if cache_state == "unavailable": cache.mode = "before"
            response = await get_inventory_batch_stock(["P001"], RedisInventoryService(redis_client=cache), db)
            assert response["stocks"]["P001"] == (100 if cache_state == "stale" else 2)
            assert response["sources"]["P001"] == ("redis" if cache_state == "stale" else "database")
            cache.mode = "ok"
            assert await InventorySyncService(redis_client=cache, database_service=db).sync_all_products() == 2
            assert cache.values["inventory:P001"] == 2
        finally: await db.close()
    asyncio.run(run())


def test_stale_positive_cache_is_degraded_not_confirmed_and_can_allow_sold_out_candidate(tmp_path):
    async def run():
        db = await database(tmp_path)
        try:
            cache = FakeRedis()
            sync = InventorySyncService(redis_client=cache, database_service=db)
            service = OrderService(db, sync)
            assert (await service.create_order(**order("a")))["status"] == "SUCCESS"
            assert (await service.create_order(**order("b")))["status"] == "SUCCESS"
            cache.values["inventory:P001"] = 2  # External stale publication, not authority.
            class MCP:
                async def call_tool(self, name, args):
                    return await get_inventory_batch_stock(args["product_ids"], RedisInventoryService(redis_client=cache), db)
            agent = InventoryAgent()
            agent.redis_service = RedisInventoryService(redis_client=cache)
            agent.inventory_query_service = InventoryQueryService(MCP(), agent.redis_service, True)
            result = await agent.run(products=[Product(product_id="P001", name="Synthetic", category="test", price=1, stock=2)])
            assert result.available_products == ["P001"] and result.degraded
            assert result.stock_states["P001"].status == "degraded_in_stock"
            assert (await db.get_inventory("P001")).stock == 0
            assert (await service.create_order(**order("c")))["error_code"] == "INSUFFICIENT_STOCK"
        finally: await db.close()
    asyncio.run(run())


def percentile(values, p):
    values = sorted(values)
    index = (len(values) - 1) * p
    lo = int(index)
    hi = min(lo + 1, len(values) - 1)
    return round(values[lo] + (values[hi] - values[lo]) * (index - lo), 3)


def summary(values):
    if not values:
        return {"n": 0, "p50_ms": None, "p95_ms": None, "min_ms": None, "max_ms": None}
    return {"n": len(values), "p50_ms": percentile(values, .5), "p95_ms": percentile(values, .95),
            "min_ms": round(min(values), 3), "max_ms": round(max(values), 3)}


def test_local_transaction_lock_and_fake_network_measurement(tmp_path, capsys):
    async def run():
        db = await database(tmp_path)
        try:
            measurements = {}
            for label, delay, mode in [("normal", 0, "ok"), ("fake_slow", .03, "ok"), ("fake_timeout", .03, "before")]:
                holds, redis_times = [], []
                cache = FakeRedis()
                cache.delay, cache.mode = delay, mode
                sync = InventorySyncService(redis_client=cache, database_service=db)
                service = OrderService(db, sync)
                begin = {}
                @event.listens_for(db.engine.sync_engine, "after_cursor_execute")
                def acquired(c, cursor, statement, params, context, many):
                    if statement == "BEGIN IMMEDIATE": begin["time"] = time.perf_counter()
                original = service._commit
                async def timed_commit(session):
                    await original(session)
                    holds.append((time.perf_counter() - begin["time"]) * 1000)
                service._commit = timed_commit
                for i in range(10):
                    # Isolated measurement resets authoritative synthetic fixture only.
                    from models.database_models import InventoryModel
                    from sqlalchemy import update
                    async with db.session_factory() as session:
                        await session.execute(update(InventoryModel).values(stock=2))
                        await session.commit()
                    sync._unavailable_until = 0  # Measure timeout every sample, not breaker shortcut.
                    result = await service.create_order(**order(f"{label}-{i}"))
                    assert result["status"] == "SUCCESS"
                redis_times.extend(cache.timings)
                event.remove(db.engine.sync_engine, "after_cursor_execute", acquired)
                measurements[label] = {"writer_lock_hold": summary(holds), "fake_set": summary(redis_times)}
            with capsys.disabled():
                print("CONSISTENCY_PERFORMANCE=" + json.dumps(measurements, sort_keys=True))
        finally: await db.close()
    asyncio.run(run())


def test_lock_wait_and_mcp_queue_are_separate_measurements(tmp_path, monkeypatch, capsys):
    async def run():
        db = await database(tmp_path)
        other = DatabaseService(str(db.engine.url))
        client = None
        try:
            results = {}
            from models.database_models import InventoryModel
            from sqlalchemy import update
            for pid in ("P001", "P002"):
                waits = []
                for i in range(10):
                    async with db.session_factory() as session:
                        await session.execute(update(InventoryModel).values(stock=2))
                        await session.commit()
                    cache = FakeRedis()
                    cache.block = True
                    attempted = asyncio.Event()
                    times = {}
                    @event.listens_for(other.engine.sync_engine, "before_cursor_execute")
                    def before(c, cursor, statement, params, context, many):
                        if statement == "BEGIN IMMEDIATE":
                            times["begin"] = time.perf_counter()
                            attempted.set()
                    @event.listens_for(other.engine.sync_engine, "after_cursor_execute")
                    def after(c, cursor, statement, params, context, many):
                        if statement == "BEGIN IMMEDIATE":
                            waits.append((time.perf_counter() - times["begin"]) * 1000)
                    a = OrderService(db, InventorySyncService(redis_client=cache, database_service=db))
                    b = OrderService(other, InventorySyncService(redis_client=cache, database_service=other))
                    commit = a._commit
                    async def hold_sqlite_commit(session):
                        cache.entered.set()
                        await cache.release.wait()
                        await commit(session)
                    a._commit = hold_sqlite_commit
                    first = asyncio.create_task(a.create_order(**order(f"first-{pid}-{i}")))
                    await cache.entered.wait()
                    second = asyncio.create_task(b.create_order(**order(f"second-{pid}-{i}", pid)))
                    await attempted.wait()
                    await asyncio.sleep(.03)  # Inject 30ms held lock after known SQL attempt.
                    cache.release.set()
                    assert all(r["status"] == "SUCCESS" for r in await asyncio.gather(first, second))
                    event.remove(other.engine.sync_engine, "before_cursor_execute", before)
                    event.remove(other.engine.sync_engine, "after_cursor_execute", after)
                results["same_product" if pid == "P001" else "different_product"] = summary(waits)
            queue_waits, db_waits = [], []
            class Transport:
                def __init__(self): self.entered = asyncio.Event(); self.release = asyncio.Event()
                async def __aenter__(self): return self
                async def __aexit__(self, *args): pass
                async def call_tool(self, name, args, **kwargs):
                    if name == "health_check":
                        self.entered.set()
                        await self.release.wait()
                        payload = {"status": "ok"}
                    else:
                        queue_waits.append((time.perf_counter() - enqueued["time"]) * 1000)
                        payload = await service.create_order(**args)
                    return SimpleNamespace(is_error=False, structured_content=payload, content=[])
            transport = Transport()
            monkeypatch.setattr("services.mcp_client.Client", lambda *a, **k: transport)
            client = MCPClient(enabled=True, timeout=2, server=object())
            service = OrderService(db, InventorySyncService(redis_client=FakeRedis(), database_service=db))
            enqueued, begin = {}, {}
            @event.listens_for(db.engine.sync_engine, "before_cursor_execute")
            def before_queue(c, cursor, statement, params, context, many):
                if statement == "BEGIN IMMEDIATE": begin["time"] = time.perf_counter()
            @event.listens_for(db.engine.sync_engine, "after_cursor_execute")
            def after_queue(c, cursor, statement, params, context, many):
                if statement == "BEGIN IMMEDIATE": db_waits.append((time.perf_counter() - begin["time"]) * 1000)
            for i in range(10):
                async with db.session_factory() as session:
                    await session.execute(update(InventoryModel).values(stock=2))
                    await session.commit()
                transport.entered.clear(); transport.release.clear()
                health = asyncio.create_task(client.call_tool("health_check", {}))
                await transport.entered.wait()
                purchase = asyncio.create_task(client.call_tool("place_order", order(f"queue-{i}")))
                while client._queue.empty(): await asyncio.sleep(0)
                enqueued["time"] = time.perf_counter()
                await asyncio.sleep(.03)  # Controlled prior tool duration.
                transport.release.set()
                assert (await purchase)["status"] == "SUCCESS"
                await health
            results["mcp_queue_wait"] = summary(queue_waits)
            results["db_begin_during_mcp_serial"] = summary(db_waits)
            with capsys.disabled(): print("CONSISTENCY_WAIT=" + json.dumps(results, sort_keys=True))
        finally:
            if client: await client.close()
            await other.close()
            await db.close()
    asyncio.run(run())


def test_commit_acknowledgement_loss_has_committed_receipt_and_no_compensation(tmp_path):
    async def run():
        db = await database(tmp_path)
        try:
            cache = FakeRedis()
            service = OrderService(db, InventorySyncService(redis_client=cache, database_service=db))
            commit = service._commit
            async def lost_ack(session):
                await commit(session)
                raise SQLAlchemyError("synthetic postcommit lost acknowledgement")
            service._commit = lost_ack
            assert (await service.create_order(**order()))["status"] == "UNKNOWN"
            assert (await service.get_order_status("synthetic-user", "request-a"))["status"] == "SUCCESS"
            assert (await service.create_order(**order()))["status"] == "SUCCESS"
            assert await snapshot(db) == {"stock": 1, "orders": 1, "receipts": ["SUCCESS"]}
            assert cache.writes == []
        finally: await db.close()
    asyncio.run(run())
