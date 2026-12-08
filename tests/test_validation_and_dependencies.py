"""Offline boundary/dependency regressions: no provider, stdio, real DB or Redis."""
import asyncio
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from mcp import Client
from pydantic import ValidationError

import main
import orchestrator.graph as graph_module
import mcp_server.server as server_module
from agents.base_agent import BaseAgent
from agents.inventory_agent import InventoryAgent
from agents.marketing_copy_agent import MarketingCopyAgent
from agents.product_rec_agent import ProductRecAgent
from agents.user_profile_agent import UserProfileAgent
from models.schemas import (Product, RecommendationRequest, RecommendationResponse,
                            UserProfile, UserProfileResult, MarketingCopyResult,
                            InventoryResult)
from models.tool_schemas import BatchStockResponse
from orchestrator.supervisor import SupervisorOrchestrator
from services.inventory_query_service import InventoryQueryService
from services.llm_validation import OutputError
from services.mcp_client import MCPClient
from services.product_query_service import ProductQueryService


def product(pid="A", stock=10):
    return Product(product_id=pid, name=pid, category="test", price=20, stock=stock)


class FakeLLM:
    def __init__(self, *responses, delay=0):
        self.responses = list(responses)
        self.calls = []
        self.delay = delay

    async def ainvoke(self, messages):
        self.calls.append(messages)
        await asyncio.sleep(self.delay)
        return SimpleNamespace(content=self.responses[min(len(self.calls)-1, len(self.responses)-1)])


@pytest.mark.parametrize("count", [0, -1, 21])
def test_num_items_invalid(count):
    with pytest.raises(ValidationError):
        RecommendationRequest(user_id="u", num_items=count)


def test_business_ranges_and_numeric_compatibility():
    with pytest.raises(ValidationError):
        UserProfile(user_id="u", price_range=(5000, 10))
    with pytest.raises(ValidationError):
        UserProfile(user_id="u", rfm_score={"recency": 2})
    assert UserProfile(user_id="u", rfm_score={"custom_count": 20}).rfm_score["custom_count"] == 20
    with pytest.raises(ValidationError):
        product(stock=-1)
    assert Product(product_id="A", name="A", category="test", price="20", score=150).price == 20


PROFILE_JSON = json.dumps({"segments": ["active"], "preferred_categories": [],
                           "price_range": [0, 10000], "rfm_score": {}})


@pytest.mark.parametrize("bad,code", [
    ("not json", "LLM_JSON_ERROR"),
    ("[]", "LLM_SCHEMA_ERROR"),
    ('{"segments":["active"],"preferred_categories":[3],"price_range":[0,10]}', "LLM_SCHEMA_ERROR"),
])
def test_profile_repair_once_or_marked_fallback(bad, code):
    agent = UserProfileAgent()
    agent.llm = FakeLLM(bad, PROFILE_JSON)
    result = asyncio.run(agent.run(user_id="u"))
    assert result.success and not result.degraded
    assert len(agent.llm.calls) == 2
    assert "修正" in agent.llm.calls[1][-1].content
    agent.llm = FakeLLM(bad)
    result = asyncio.run(agent.run(user_id="u"))
    assert not result.success and result.degraded and result.error_code == code
    assert result.profile is not None
    assert result.data["generation_attempts"] == 2
    assert len(agent.llm.calls) == 2


def test_repair_skipped_without_budget():
    agent = UserProfileAgent()
    agent.timeout = .4
    agent.llm = FakeLLM("bad", delay=.01)
    result = asyncio.run(agent.run(user_id="u"))
    assert result.degraded and len(agent.llm.calls) == 1


@pytest.mark.parametrize("bad", ['{}', '[3]', '["OUTSIDE"]'])
def test_rank_schema_or_business_rejects(bad):
    with pytest.raises((ValidationError, OutputError)):
        ProductRecAgent._parse_ranked_ids(bad, {"A"})


def test_rank_preserves_order_deduplicates():
    assert ProductRecAgent._parse_ranked_ids('["B","A","B"]', {"A", "B"}) == ["B", "A"]


@pytest.mark.parametrize("bad", [
    '[{"copy":"text"}]', '[{"product_id":"OUTSIDE","copy":"text"}]',
    '[{"product_id":"A","copy":" "}]',
    '[{"product_id":"A","copy":"text"},{"product_id":"A","copy":"again"}]',
    '[{"product_id":"A","copy":3}]', '{}',
])
def test_copy_invalid_is_marked_and_bounded(bad):
    agent = MarketingCopyAgent()
    agent.llm = FakeLLM(bad)
    result = asyncio.run(agent.run(products=[product()]))
    assert result.copies == [] and result.degraded and not result.success
    assert result.error_code in {"LLM_SCHEMA_ERROR", "LLM_BUSINESS_ERROR"}
    assert len(agent.llm.calls) == 2


def test_copy_repair_valid_and_coverage():
    agent = MarketingCopyAgent()
    agent.llm = FakeLLM('[]', '[{"product_id":"A","copy":"valid"}]')
    result = asyncio.run(agent.run(products=[product()]))
    assert result.success and result.copies == [{"product_id":"A", "copy":"valid"}]


class FakeMCP:
    def __init__(self, response): self.response = response
    async def call_tool(self, *args): return self.response


class FakeRedis:
    async def get_batch_stock(self, ids): return {pid: 8 for pid in ids}


def test_invalid_mcp_stock_falls_back_not_truncated():
    service = InventoryQueryService(mcp_client=FakeMCP({"stocks": {"A": 1.5}}),
                                    redis_service=FakeRedis(), mcp_enabled=True)
    result = asyncio.run(service.get_batch_stock_details(["A"]))
    assert result.stocks == {"A": 8} and result.sources == {"A": "redis"}


def test_bad_products_logged_and_whole_batch_falls_back(capsys):
    class Repository:
        async def get_products(self): return [product("REPO")]
    service = ProductQueryService(Repository(), FakeMCP([product().model_dump(), {"price": "bad"}]), True)
    result = asyncio.run(service.search_products())
    assert [p.product_id for p in result] == ["REPO"]
    assert "product_query.invalid_products" in capsys.readouterr().out
    # Indexed diagnostics are also verified directly (no rejected values in logs).
    with pytest.raises(ValidationError) as caught:
        service._extract_products([product().model_dump(), {"price": "bad"}])
    assert caught.value.errors()[0]["loc"][0] == 1


def test_mcp_published_schema_and_invalid_wire_output(monkeypatch):
    async def bad_search(**kwargs): return [{"price": "bad"}]
    monkeypatch.setattr(server_module, "search_products", bad_search)
    async def scenario():
        async with Client(server_module.mcp) as client:
            tools = {t.name: t for t in (await client.list_tools()).tools}
            assert "product_id" in json.dumps(tools["search_products"].output_schema)
            assert "stocks" in tools["get_inventory_batch_stock"].output_schema["required"]
            bad = await client.call_tool("get_inventory_batch_stock", {"product_ids": [3]})
            assert bad.is_error  # rejected before touching Redis
            result = await client.call_tool("search_products", {})
            assert result.is_error
        client = MCPClient(enabled=True, server=server_module.mcp)
        try:
            assert await client.call_tool("search_products", {}) is None
        finally:
            await client.close()
    asyncio.run(scenario())


def test_inventory_source_states():
    class Query:
        async def get_batch_stock_details(self, ids):
            return BatchStockResponse(stocks={"A": 5, "B": 0, "C": None, "D": None},
                                      sources={"A": "database", "B": "redis", "C": "unknown", "D": "unknown"})
    agent = InventoryAgent()
    agent.inventory_query_service = Query()
    result = asyncio.run(agent.run(products=[product("A"), product("B"), product("C", 4), product("D", 0)]))
    assert result.available_products == ["A", "C"]
    assert {pid: s.status for pid, s in result.stock_states.items()} == {
        "A": "confirmed_in_stock", "B": "out_of_stock", "C": "degraded_in_stock", "D": "unknown"}
    assert result.stock_states["C"].source == "product_stock" and result.degraded


class ProfileAgent:
    async def run(self, **kwargs): return UserProfileResult(profile=None)


class CopyAgent:
    async def run(self, **kwargs): return MarketingCopyResult(copies=[])


def setup_pipeline(monkeypatch, available):
    candidates = [product("A"), product("B")]
    rec = ProductRecAgent()
    recalls, checked = [], []
    async def recall(*args):
        recalls.append(1)
        return candidates
    rec._recall = recall
    class Inventory:
        async def run(self, **kwargs):
            checked.append([p.product_id for p in kwargs["products"]])
            return InventoryResult(available_products=available)
    sup = SupervisorOrchestrator()
    sup.user_profile_agent = ProfileAgent()
    sup.product_rec_agent = rec
    sup.inventory_agent = Inventory()
    sup.marketing_copy_agent = CopyAgent()
    monkeypatch.setattr(main, "supervisor", sup)
    monkeypatch.setattr(graph_module, "user_profile_agent", sup.user_profile_agent)
    monkeypatch.setattr(graph_module, "product_rec_agent", rec)
    monkeypatch.setattr(graph_module, "inventory_agent", sup.inventory_agent)
    monkeypatch.setattr(graph_module, "marketing_copy_agent", sup.marketing_copy_agent)
    monkeypatch.setattr(main, "rec_graph", graph_module.build_recommendation_graph())
    return recalls, checked


@pytest.mark.parametrize("available,expected", [([], []), (["B"], ["B"]), (["OUTSIDE"], [])])
def test_same_candidates_and_no_empty_filter_fail_open(monkeypatch, available, expected):
    recalls, checked = setup_pipeline(monkeypatch, available)
    client = TestClient(main.app)  # no lifespan: no real sync/startup
    for route in ("/api/v1/recommend", "/api/v1/recommend/graph"):
        response = client.post(route, json={"user_id": "u", "num_items": 2})
        assert response.status_code == 200
        model = RecommendationResponse.model_validate(response.json())
        assert [p.product_id for p in model.products] == expected
        assert "agent_results" in response.json()
    assert len(recalls) == 2  # once per HTTP request, never in the ranking stage
    assert checked == [["A", "B"], ["A", "B"]]


def test_response_rechecks_mutation_and_copy_relationships():
    p = product()
    p.price = -1
    with pytest.raises(ValidationError):
        RecommendationResponse(request_id="r", user_id="u", products=[p])
    with pytest.raises(ValidationError):
        RecommendationResponse(request_id="r", user_id="u", products=[product(), product()])
    with pytest.raises(ValidationError):
        RecommendationResponse(request_id="r", user_id="u", products=[product()],
                               marketing_copies=[{"product_id": "B", "copy": "text"}])


@pytest.mark.parametrize("route", ["/api/v1/recommend", "/api/v1/recommend/graph"])
def test_both_api_request_constraints(route):
    assert TestClient(main.app).post(route, json={"user_id": "u", "num_items": 0}).status_code == 422


def test_rank_failure_repairs_once_then_returns_candidate_fallback():
    agent = ProductRecAgent()
    agent.llm = FakeLLM('["OUTSIDE"]')
    async def recall(*args): return [product("A"), product("B")]
    agent._recall = recall
    result = asyncio.run(agent.run(user_profile=UserProfile(user_id="u"), num_items=2))
    assert not result.success and result.degraded and result.error_code == "LLM_BUSINESS_ERROR"
    assert [p.product_id for p in result.products] == ["A", "B"]
    assert len(agent.llm.calls) == 2


def test_external_error_does_not_trigger_validation_repair():
    import httpx
    from openai import APIConnectionError
    class Failure:
        calls = 0
        async def ainvoke(self, messages):
            self.calls += 1
            raise APIConnectionError(request=httpx.Request("POST", "https://local.invalid"))
    agent = UserProfileAgent()
    agent.llm = Failure()
    result = asyncio.run(agent.run(user_id="u"))
    assert result.degraded and result.error_code == "LLM_EXTERNAL_ERROR"
    assert agent.llm.calls == 1


def test_order_invalid_result_is_not_reexecuted_or_classified_as_bad_request(monkeypatch):
    from agents.order_agent import OrderAgent
    from routers.orders import get_order_agent
    class OrderMCP:
        calls = 0
        async def call_tool(self, *args):
            self.calls += 1
            return {"order_id": "O", "status": "SUCCESS", "product_id": "A", "quantity": "bad"}
    mcp = OrderMCP()
    agent = OrderAgent(mcp_client=mcp)
    main.app.dependency_overrides[get_order_agent] = lambda: agent
    try:
        response = TestClient(main.app).post("/api/v1/orders", json={"user_id": "u", "product_id": "A", "quantity": 1}, headers={"Idempotency-Key": "validation-test"})
    finally:
        main.app.dependency_overrides.pop(get_order_agent, None)
    assert response.status_code == 202 and response.json()['status'] == 'UNKNOWN' and mcp.calls == 1


def test_unknown_source_with_quantity_is_not_eligible():
    class Query:
        async def get_batch_stock_details(self, ids):
            return BatchStockResponse(stocks={"A": 5}, sources={"A": "unknown"})
    agent = InventoryAgent()
    agent.inventory_query_service = Query()
    result = asyncio.run(agent.run(products=[product()]))
    assert result.available_products == [] and result.stock_states["A"].status == "unknown"
