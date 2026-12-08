"""Persistent MCP lifecycle, recovery, sharing, and serialization tests."""

from __future__ import annotations

import asyncio
import os
import sys
from types import SimpleNamespace
from typing import Any

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import services.mcp_client as mcp_client_module
from services.inventory_query_service import InventoryQueryService
from services.mcp_client import MCPClient


def tool_result(payload: Any = None, *, is_error: bool = False):
    return SimpleNamespace(
        is_error=is_error,
        structured_content=payload,
        content=[],
    )


class FakeClientFactory:
    def __init__(self, plans: list[Any] | None = None, delay: float = 0.0):
        self.plans = list(plans or [])
        self.delay = delay
        self.created = 0
        self.entered = 0
        self.exited = 0
        self.calls: list[str] = []
        self.active_calls = 0
        self.max_active_calls = 0

    def __call__(self, target, **kwargs):
        index = self.created
        self.created += 1
        plan = self.plans[index] if index < len(self.plans) else None
        return FakeClient(self, plan)


class FakeClient:
    def __init__(self, factory: FakeClientFactory, plan: Any):
        self.factory = factory
        self.plan = plan
        self.call_count = 0

    async def __aenter__(self):
        if self.plan == "enter_failure":
            raise ConnectionError("process exited during initialize")
        self.factory.entered += 1
        return self

    async def __aexit__(self, exc_type, exc, tb):
        self.factory.exited += 1

    async def call_tool(self, tool_name, arguments, **kwargs):
        self.factory.calls.append(tool_name)
        self.factory.active_calls += 1
        self.factory.max_active_calls = max(
            self.factory.max_active_calls, self.factory.active_calls
        )
        try:
            if self.factory.delay:
                await asyncio.sleep(self.factory.delay)
            if self.plan == "transport_failure" and self.call_count == 0:
                self.call_count += 1
                raise BrokenPipeError("broken pipe")
            if self.plan == "business_error":
                return tool_result({"error": "product not found"}, is_error=True)
            if isinstance(self.plan, dict):
                return tool_result(self.plan)
            if tool_name == "health_check":
                return tool_result({"status": "ok"})
            if tool_name == "search_products":
                return tool_result({"result": []})
            if tool_name == "get_inventory_batch_stock":
                return tool_result({"stocks": {pid: 10 for pid in arguments["product_ids"]}})
            return tool_result({"tool": tool_name, "arguments": arguments})
        finally:
            self.factory.active_calls -= 1


class FakeRedisFallback:
    async def get_batch_stock(self, product_ids):
        return {product_id: 77 for product_id in product_ids}


def make_client(monkeypatch, factory: FakeClientFactory) -> MCPClient:
    monkeypatch.setattr(mcp_client_module, "Client", factory)
    return MCPClient(enabled=True, timeout=1.0, server=object())


def test_first_call_starts_session_and_second_reuses_it(monkeypatch):
    async def scenario():
        factory = FakeClientFactory()
        client = make_client(monkeypatch, factory)
        first = await client.call_tool("health_check", {})
        second = await client.call_tool("health_check", {})
        assert first == second == {"status": "ok"}
        assert client.start_count == 1
        assert factory.created == factory.entered == 1
        await client.close()

    asyncio.run(scenario())


def test_explicit_start_is_idempotent(monkeypatch):
    async def scenario():
        factory = FakeClientFactory()
        client = make_client(monkeypatch, factory)
        assert await client.start() is True
        assert await client.start() is True
        assert factory.created == 1
        await client.close()

    asyncio.run(scenario())


def test_many_calls_start_only_one_server(monkeypatch):
    async def scenario():
        factory = FakeClientFactory()
        client = make_client(monkeypatch, factory)
        for _ in range(10):
            assert await client.call_tool("health_check", {}) is not None
        assert factory.created == 1
        await client.close()

    asyncio.run(scenario())


def test_close_releases_resources_and_is_idempotent(monkeypatch):
    async def scenario():
        factory = FakeClientFactory()
        client = make_client(monkeypatch, factory)
        await client.call_tool("health_check", {})
        await client.close()
        await client.close()
        assert factory.exited == 1
        assert client.state == mcp_client_module.STOPPED

    asyncio.run(scenario())


def test_transport_failure_reconnects_once_and_retries_call(monkeypatch):
    async def scenario():
        factory = FakeClientFactory(
            ["transport_failure", {"status": "ok"}]
        )
        client = make_client(monkeypatch, factory)
        result = await client.call_tool("health_check", {})
        assert result == {"status": "ok"}
        assert factory.created == 2
        assert client.start_count == 2
        await client.close()

    asyncio.run(scenario())


def test_reconnect_failure_allows_inventory_fallback(monkeypatch):
    async def scenario():
        factory = FakeClientFactory(["transport_failure", "enter_failure"])
        client = make_client(monkeypatch, factory)
        service = InventoryQueryService(
            mcp_client=client,
            redis_service=FakeRedisFallback(),  # type: ignore[arg-type]
            mcp_enabled=True,
        )
        result = await service.get_batch_stock(["P001", "P002"])
        assert result == {"P001": 77, "P002": 77}
        assert factory.created == 2
        await client.close()

    asyncio.run(scenario())


def test_concurrent_calls_are_serialized_safely(monkeypatch):
    async def scenario():
        factory = FakeClientFactory(delay=0.01)
        client = make_client(monkeypatch, factory)
        results = await asyncio.gather(
            *(client.call_tool("health_check", {"index": i}) for i in range(8))
        )
        assert all(result is not None for result in results)
        assert factory.max_active_calls == 1
        assert factory.created == 1
        await client.close()

    asyncio.run(scenario())


def test_different_tools_share_one_session(monkeypatch):
    async def scenario():
        factory = FakeClientFactory()
        client = make_client(monkeypatch, factory)
        await client.call_tool("search_products", {"category": "手机"})
        await client.call_tool(
            "get_inventory_batch_stock", {"product_ids": ["P001"]}
        )
        assert factory.calls == ["search_products", "get_inventory_batch_stock"]
        assert factory.created == 1
        await client.close()

    asyncio.run(scenario())


def test_agents_use_the_same_process_client():
    from agents.inventory_agent import InventoryAgent
    from agents.order_agent import OrderAgent
    from agents.product_rec_agent import ProductRecAgent

    inventory_client = InventoryAgent().inventory_query_service.mcp_client
    product_client = ProductRecAgent().product_query_service.mcp_client
    order_client = OrderAgent().mcp_client

    assert inventory_client is product_client is order_client


def test_business_error_does_not_restart_session(monkeypatch):
    async def scenario():
        factory = FakeClientFactory(["business_error"])
        client = make_client(monkeypatch, factory)
        assert await client.call_tool("search_products", {}) is None
        assert await client.call_tool("search_products", {}) is None
        assert factory.created == 1
        assert client.start_count == 1
        await client.close()

    asyncio.run(scenario())


def test_order_transport_failure_is_not_replayed(monkeypatch):
    async def scenario():
        factory = FakeClientFactory(["transport_failure"])
        client = make_client(monkeypatch, factory)
        result = await client.call_tool("place_order", {"user_id": "u", "product_id": "P001", "quantity": 1, "idempotency_key": "broken-pipe"})
        assert result['status'] == 'UNKNOWN'
        assert factory.calls == ["place_order"]
        assert factory.created == 1
        await client.close()
    asyncio.run(scenario())
