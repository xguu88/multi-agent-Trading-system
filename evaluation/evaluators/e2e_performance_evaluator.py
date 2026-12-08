from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

import httpx

from config import get_settings
from evaluation.evaluators.base import BaseEvaluator
from evaluation.metrics.performance_metrics import e2e_request_summary, latency_summary
from evaluation.models import CaseResult, SuiteResult
from models.schemas import RecommendationResponse


RECOMMENDATION_PAYLOADS = [
    {"user_id": "eval_user", "scene": "5000以内手机，拍照好", "num_items": 3},
    {"user_id": "eval_user", "scene": "推荐无线耳机", "num_items": 3},
    {"user_id": "eval_user", "scene": "预算3000以内的商品", "num_items": 3},
    {"user_id": "eval_user", "scene": "想送朋友一件实用的数码产品", "num_items": 3},
    {"user_id": "eval_user", "scene": "homepage", "num_items": 3},
]


class E2EPerformanceEvaluator(BaseEvaluator):
    """Sequential real HTTP evaluation; never calls production internals directly."""

    suite_name = "performance_e2e"

    def __init__(self, config=None, http_client: Any | None = None) -> None:
        super().__init__(config)
        self.http_client = http_client

    async def _evaluate(self, **kwargs) -> SuiteResult:
        runs = max(1, int(kwargs.get("runs", self.config.default_runs)))
        warmup = max(0, int(kwargs.get("warmup", self.config.default_warmup)))
        include_order = bool(kwargs.get("include_order_write", False))
        client = self.http_client or httpx.AsyncClient(
            base_url=self.config.e2e_base_url,
            timeout=self.config.e2e_timeout_seconds,
        )
        owns_client = self.http_client is None
        try:
            health = await self._health(client)
            if not health["ok"]:
                message = (
                    "E2E evaluation requires running FastAPI service: "
                    f"{self.config.e2e_base_url}"
                )
                case = CaseResult(
                    "e2e-service-health", self.suite_name, False,
                    expected="healthy", actual=health, failure_reason=message,
                    status="SKIPPED",
                )
                return SuiteResult(self.suite_name, [case], {
                    "fastapi_url": self.config.e2e_base_url,
                    "health": "UNAVAILABLE", "skip_reason": message,
                    "mcp_latency": "UNAVAILABLE", "llm_latency": "UNAVAILABLE",
                    "token_usage": "UNAVAILABLE",
                })

            for endpoint in ("/api/v1/recommend", "/api/v1/recommend/graph"):
                for index in range(warmup):
                    await self._post(
                        client, endpoint,
                        RECOMMENDATION_PAYLOADS[index % len(RECOMMENDATION_PAYLOADS)],
                        index, measured=False,
                    )

            recommend_records = await self._measure_endpoint(
                client, "/api/v1/recommend", runs, validate_recommend=True
            )
            graph_records = await self._measure_endpoint(
                client, "/api/v1/recommend/graph", runs, validate_recommend=False
            )
            recommend = e2e_request_summary(recommend_records)
            graph = e2e_request_summary(graph_records)
            agent_breakdown = self._agent_breakdown(recommend_records)
            agent_failures = self._agent_failures(recommend_records)
            fallback_active = any(record.get("fallback_active") for record in recommend_records)

            cases = [
                self._endpoint_case("recommend", recommend, self.config.thresholds.e2e_recommend_p95_ms),
                self._endpoint_case("graph", graph, self.config.thresholds.e2e_graph_p95_ms),
            ]
            order_reason = (
                "SKIPPED: no safe public HTTP restore/delete API exists; real order state was not modified"
            )
            cases.append(CaseResult(
                "e2e-order", self.suite_name, False,
                expected="explicit safe write", actual="not executed",
                failure_reason=order_reason if include_order else "--include-order-write not supplied",
                status="SKIPPED",
            ))

            settings = get_settings()
            metrics: dict[str, Any] = {
                "fastapi_url": self.config.e2e_base_url,
                "health": "healthy", "model": health.get("model", "UNAVAILABLE"),
                "mcp_enabled": settings.mcp_enabled,
                "redis_status": "UNAVAILABLE", "database": "service-managed SQLite (not directly probed)",
                "runs_per_endpoint": runs, "warmup_per_endpoint": warmup,
                **{f"recommend_{key}": value for key, value in recommend.items()},
                **{f"graph_{key}": value for key, value in graph.items()},
                "order_executed": False, "order_status": order_reason,
                "agent_latency_breakdown": agent_breakdown,
                "agent_failure_summary": agent_failures,
                "graph_agent_status": (
                    "UNAVAILABLE: /api/v1/recommend/graph response does not expose agent_results"
                ),
                "mcp_latency": "UNAVAILABLE", "llm_latency": "UNAVAILABLE",
                "token_usage": "UNAVAILABLE", "fallback_active": fallback_active,
                "sampling_mode": "Sequential E2E RPS (not a concurrent load-test throughput)",
                "observed_bottleneck": self._bottleneck(recommend, graph),
                "sample_records": recommend_records + graph_records,
            }
            return SuiteResult(self.suite_name, cases, metrics)
        finally:
            if owns_client:
                await client.aclose()

    async def _health(self, client) -> dict[str, Any]:
        try:
            response = await client.get("/health")
            payload = response.json()
            return {
                "ok": response.status_code == 200 and payload.get("status") == "healthy",
                "status_code": response.status_code,
                "model": payload.get("model"),
            }
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    async def _measure_endpoint(
        self, client, endpoint: str, runs: int, validate_recommend: bool
    ) -> list[dict[str, Any]]:
        records = []
        for index in range(runs):
            record = await self._post(
                client, endpoint,
                RECOMMENDATION_PAYLOADS[index % len(RECOMMENDATION_PAYLOADS)],
                index, measured=True,
            )
            if record["success"]:
                body = record.get("body", {})
                valid, error, fallback = self._validate_response(body, validate_recommend)
                record["success"] = valid
                record["error"] = error
                record["fallback_active"] = fallback
            records.append(record)
        return records

    async def _post(self, client, endpoint, payload, index, measured):
        started_wall = datetime.now(timezone.utc).isoformat()
        started = time.perf_counter()
        try:
            response = await client.post(endpoint, json=payload)
            latency = (time.perf_counter() - started) * 1000
            body = response.json()
            return {
                "endpoint": endpoint, "request_index": index,
                "start_time": started_wall,
                "end_time": datetime.now(timezone.utc).isoformat(),
                "latency_ms": latency, "http_status": response.status_code,
                "success": response.status_code == 200, "error": None,
                "body": body if measured else {},
            }
        except Exception as exc:
            return {
                "endpoint": endpoint, "request_index": index,
                "start_time": started_wall,
                "end_time": datetime.now(timezone.utc).isoformat(),
                "latency_ms": (time.perf_counter() - started) * 1000,
                "http_status": None, "success": False, "error": str(exc),
            }

    @staticmethod
    def _validate_response(body: dict[str, Any], recommend: bool):
        if recommend:
            try:
                RecommendationResponse.model_validate(body)
            except Exception as exc:
                return False, f"invalid RecommendationResponse: {exc}", False
            agent_results = body.get("agent_results", {})
            fallback = any(not value.get("success", False) for value in agent_results.values())
            valid = bool(body.get("request_id") and body.get("products") and agent_results)
            return valid and not fallback, "agent fallback active" if fallback else None, fallback
        valid = bool(body.get("request_id") and isinstance(body.get("products"), list))
        return valid, None if valid else "invalid graph response", False

    def _endpoint_case(self, endpoint, summary, p95_threshold):
        success_ok = summary["success_rate"] >= self.config.thresholds.e2e_success_rate
        latency_ok = summary["p95_ms"] <= p95_threshold
        passed = success_ok and latency_ok
        return CaseResult(
            f"e2e-{endpoint}", self.suite_name, passed,
            {key: float(value) for key, value in summary.items()},
            {"success_rate": self.config.thresholds.e2e_success_rate, "p95_ms": p95_threshold},
            summary, None if passed else "E2E成功率或P95未达到项目验收阈值",
        )

    @staticmethod
    def _agent_breakdown(records):
        values: dict[str, list[float]] = {}
        for record in records:
            for name, result in record.get("body", {}).get("agent_results", {}).items():
                latency = result.get("latency_ms")
                if isinstance(latency, (int, float)):
                    values.setdefault(name, []).append(float(latency))
        return {name: latency_summary(latencies) for name, latencies in values.items()}

    @staticmethod
    def _agent_failures(records):
        failures: dict[str, dict[str, Any]] = {}
        for record in records:
            for name, result in record.get("body", {}).get("agent_results", {}).items():
                if result.get("success", False):
                    continue
                entry = failures.setdefault(name, {"count": 0, "errors": []})
                entry["count"] += 1
                error = result.get("error")
                if error and error not in entry["errors"]:
                    entry["errors"].append(error)
        return failures

    @staticmethod
    def _bottleneck(recommend, graph):
        if not recommend["count"] and not graph["count"]:
            return "UNAVAILABLE"
        name, summary = max(
            (("recommend", recommend), ("graph", graph)),
            key=lambda item: item[1]["p95_ms"],
        )
        return {
            "endpoint": name, "evidence_p95_ms": summary["p95_ms"],
            "possible_cause": "combined HTTP, orchestration, MCP, storage and LLM path",
            "suggested_optimization": "profile the slow endpoint in a separate production optimization phase",
        }
