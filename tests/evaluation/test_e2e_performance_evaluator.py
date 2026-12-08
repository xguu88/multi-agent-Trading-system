import asyncio

from evaluation.config import EvaluationConfig
from evaluation.evaluators.e2e_performance_evaluator import E2EPerformanceEvaluator


class FakeResponse:
    def __init__(self, status_code, payload):
        self.status_code, self.payload = status_code, payload

    def json(self):
        return self.payload


class FakeHTTPClient:
    def __init__(self, healthy=True):
        self.healthy, self.calls = healthy, []

    async def get(self, path):
        self.calls.append(("GET", path, None))
        if not self.healthy:
            raise ConnectionError("service unavailable")
        return FakeResponse(200, {"status": "healthy", "model": "production-model"})

    async def post(self, path, json):
        self.calls.append(("POST", path, json))
        if path == "/api/v1/recommend":
            return FakeResponse(200, {
                "request_id": "REQ", "user_id": json["user_id"],
                "products": [{"product_id": "P001", "name": "Phone", "category": "手机", "price": 1000}],
                "marketing_copies": [], "agent_results": {
                    "user_profile": {"agent_name": "user_profile", "success": True, "latency_ms": 10},
                    "product_rec": {"agent_name": "product_rec", "success": True, "latency_ms": 20},
                    "inventory": {"agent_name": "inventory", "success": True, "latency_ms": 30},
                    "marketing_copy": {"agent_name": "marketing_copy", "success": True, "latency_ms": 40},
                }, "total_latency_ms": 100,
            })
        return FakeResponse(200, {
            "request_id": "GRAPH", "user_id": json["user_id"],
            "products": [], "marketing_copies": [], "total_latency_ms": 120,
        })


def test_e2e_performance_uses_http_warmup_and_never_writes_order():
    client = FakeHTTPClient()
    evaluator = E2EPerformanceEvaluator(EvaluationConfig(), http_client=client)
    result = asyncio.run(evaluator.evaluate(runs=2, warmup=1, include_order_write=True))

    assert result.status == "PASS"
    assert result.metrics["recommend_count"] == 2
    assert result.metrics["graph_count"] == 2
    assert result.metrics["order_executed"] is False
    assert result.metrics["agent_latency_breakdown"]["inventory"]["mean"] == 30
    assert not any(call[1] == "/api/v1/orders" for call in client.calls)
    assert len([call for call in client.calls if call[0] == "POST"]) == 6


def test_e2e_performance_skips_cleanly_when_service_is_down():
    result = asyncio.run(
        E2EPerformanceEvaluator(http_client=FakeHTTPClient(healthy=False)).evaluate(
            runs=2, warmup=1
        )
    )
    assert result.status == "SKIPPED"
    assert "requires running FastAPI service" in result.metrics["skip_reason"]
