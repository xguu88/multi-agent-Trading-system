"""Run steady-state concurrent Real E2E load tests through FastAPI HTTP."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


QUERIES = [
    "5000以内手机，拍照好",
    "推荐无线耳机",
    "预算3000以内商品",
    "推荐适合办公的商品",
    "推荐性价比高的手机",
]
ENDPOINTS = {
    "recommend": "/api/v1/recommend",
    "graph": "/api/v1/recommend/graph",
}


def percentile(values: list[float], percent: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def rounded(value: float | None) -> float | None:
    return round(value, 3) if value is not None else None


def hard_constraint_pass(query: str, products: list[dict[str, Any]]) -> bool:
    if not products:
        return False
    if query == "5000以内手机，拍照好":
        return all("手机" in str(item.get("category", "")) and float(item.get("price", 1e20)) <= 5000 for item in products)
    if query == "预算3000以内商品":
        return all(float(item.get("price", 1e20)) <= 3000 for item in products)
    if query == "推荐性价比高的手机":
        return all("手机" in str(item.get("category", "")) for item in products)
    return True


def classify_error(error: str | None) -> list[str]:
    text = (error or "").lower()
    categories = []
    for category, markers in {
        "429": ("429", "ratelimit", "rate limit"),
        "timeout": ("timeout", "timed out"),
        "pool_timeout": ("pooltimeout", "pool timeout"),
        "redis": ("redis",),
        "sqlite": ("sqlite", "database is locked"),
    }.items():
        if any(marker in text for marker in markers):
            categories.append(category)
    return categories


def validate_body(endpoint: str, query: str, body: dict[str, Any]) -> dict[str, Any]:
    products = body.get("products") if isinstance(body.get("products"), list) else []
    agent_results = body.get("agent_results") if isinstance(body.get("agent_results"), dict) else {}
    failures = {
        name: value.get("error") or "success=false"
        for name, value in agent_results.items()
        if isinstance(value, dict) and not value.get("success", False)
    }
    if endpoint == "recommend":
        valid = bool(body.get("request_id") and products and agent_results)
        fallback: bool | str = bool(failures)
    else:
        valid = bool(body.get("request_id") and products)
        fallback = "UNAVAILABLE"
    return {
        "business_success": valid and not bool(failures) and hard_constraint_pass(query, products),
        "product_count": len(products),
        "hard_constraint_pass": hard_constraint_pass(query, products),
        "agent_failures": failures,
        "fallback_active": fallback,
        "agent_latencies": {
            name: value.get("latency_ms")
            for name, value in agent_results.items()
            if isinstance(value, dict) and isinstance(value.get("latency_ms"), (int, float))
        },
    }


async def one_request(
    client: httpx.AsyncClient,
    endpoint_name: str,
    concurrency: int,
    index: int,
    semaphore: asyncio.Semaphore,
    measured: bool,
) -> dict[str, Any]:
    query = QUERIES[index % len(QUERIES)]
    payload = {
        "user_id": f"stage8-{endpoint_name}-{concurrency}-{index}",
        "scene": query,
        "num_items": 3,
    }
    async with semaphore:
        started_wall = datetime.now(timezone.utc).isoformat()
        started = time.perf_counter()
        request_id = str(uuid.uuid4())
        try:
            response = await client.post(ENDPOINTS[endpoint_name], json=payload)
            latency_ms = (time.perf_counter() - started) * 1000
            body = response.json()
            validation = validate_body(endpoint_name, query, body) if response.status_code == 200 else {
                "business_success": False, "product_count": 0,
                "hard_constraint_pass": False, "agent_failures": {},
                "fallback_active": False, "agent_latencies": {},
            }
            error = None if response.status_code == 200 else f"HTTP {response.status_code}: {str(body)[:500]}"
            return {
                "request_id": body.get("request_id") or request_id,
                "endpoint": endpoint_name,
                "query": query,
                "concurrency_level": concurrency,
                "start_time": started_wall,
                "end_time": datetime.now(timezone.utc).isoformat(),
                "latency_ms": rounded(latency_ms),
                "http_status": response.status_code,
                "http_success": response.status_code == 200,
                "measured": measured,
                "error": error,
                "error_categories": classify_error(error),
                **validation,
            }
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            return {
                "request_id": request_id, "endpoint": endpoint_name, "query": query,
                "concurrency_level": concurrency, "start_time": started_wall,
                "end_time": datetime.now(timezone.utc).isoformat(),
                "latency_ms": rounded((time.perf_counter() - started) * 1000),
                "http_status": None, "http_success": False, "business_success": False,
                "product_count": 0, "hard_constraint_pass": False,
                "agent_failures": {}, "fallback_active": False, "agent_latencies": {},
                "measured": measured, "error": error, "error_categories": classify_error(error),
            }


def summarize(records: list[dict[str, Any]], wall_seconds: float, endpoint: str) -> dict[str, Any]:
    latencies = [float(item["latency_ms"]) for item in records]
    successes = sum(item["business_success"] for item in records)
    http_successes = sum(item["http_success"] for item in records)
    errors: dict[str, int] = {}
    for item in records:
        for category in item["error_categories"]:
            errors[category] = errors.get(category, 0) + 1
        for error in item["agent_failures"].values():
            for category in classify_error(str(error)):
                errors[category] = errors.get(category, 0) + 1
    agents: dict[str, list[float]] = {}
    for item in records:
        for name, latency in item["agent_latencies"].items():
            agents.setdefault(name, []).append(float(latency))
    return {
        "request_count": len(records), "success_count": successes,
        "error_count": len(records) - successes,
        "http_success_rate": round(http_successes / len(records), 4),
        "business_success_rate": round(successes / len(records), 4),
        "hard_constraint_rate": round(sum(item["hard_constraint_pass"] for item in records) / len(records), 4),
        "mean_ms": rounded(statistics.fmean(latencies)), "p50_ms": rounded(percentile(latencies, 50)),
        "p90_ms": rounded(percentile(latencies, 90)), "p95_ms": rounded(percentile(latencies, 95)),
        "p99_ms": rounded(percentile(latencies, 99)), "min_ms": rounded(min(latencies)),
        "max_ms": rounded(max(latencies)), "std_ms": rounded(statistics.pstdev(latencies)),
        "total_wall_seconds": round(wall_seconds, 4),
        "throughput_rps": round(len(records) / wall_seconds, 4),
        "fallback_count": (
            sum(item["fallback_active"] is True for item in records)
            if endpoint == "recommend" else "UNAVAILABLE"
        ),
        "error_distribution": errors,
        "agent_latency": {
            name: {"p50_ms": rounded(percentile(values, 50)), "p95_ms": rounded(percentile(values, 95)), "p99_ms": rounded(percentile(values, 99))}
            for name, values in agents.items()
        },
    }


async def measure_level(client: httpx.AsyncClient, endpoint: str, requests: int, concurrency: int) -> dict[str, Any]:
    semaphore = asyncio.Semaphore(concurrency)
    started = time.perf_counter()
    records = await asyncio.gather(*[
        one_request(client, endpoint, concurrency, index, semaphore, True)
        for index in range(requests)
    ])
    wall = time.perf_counter() - started
    return {"endpoint": endpoint, "concurrency": concurrency, "summary": summarize(records, wall, endpoint), "records": records}


async def main(args: argparse.Namespace) -> int:
    endpoint_names = list(ENDPOINTS) if args.endpoint == "both" else [args.endpoint]
    limits = httpx.Limits(max_connections=max(100, max(args.concurrencies) * 4), max_keepalive_connections=100)
    async with httpx.AsyncClient(base_url=args.base_url, timeout=args.timeout, limits=limits) as client:
        health = await client.get("/health")
        if health.status_code != 200:
            raise RuntimeError(f"FastAPI health failed: HTTP {health.status_code}")
        cold: dict[str, Any] = {}
        warmup: dict[str, list[dict[str, Any]]] = {}
        for endpoint in endpoint_names:
            cold[endpoint] = await one_request(client, endpoint, 1, 0, asyncio.Semaphore(1), False)
            warmup[endpoint] = [
                await one_request(client, endpoint, 1, index + 1, asyncio.Semaphore(1), False)
                for index in range(args.warmup)
            ]
        results = []
        for endpoint in endpoint_names:
            for concurrency in args.concurrencies:
                result = await measure_level(client, endpoint, args.requests, concurrency)
                results.append(result)
                print(json.dumps({"endpoint": endpoint, "concurrency": concurrency, **result["summary"]}, ensure_ascii=False), flush=True)
    payload = {
        "environment": {"base_url": args.base_url, "requests_per_level": args.requests, "warmup_per_endpoint": args.warmup},
        "cold_start": cold, "warmup": warmup, "results": results,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", choices=["recommend", "graph", "both"], default="recommend")
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--concurrency", type=int)
    parser.add_argument("--concurrencies", nargs="+", type=int, default=[1, 2, 5, 10, 20])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=float, default=45.0)
    parser.add_argument("--output", default=str(ROOT / "evaluation_reports" / "stage8_load_test.json"))
    parsed = parser.parse_args()
    if parsed.concurrency is not None:
        parsed.concurrencies = [parsed.concurrency]
    if parsed.requests < 1 or parsed.warmup < 0 or any(value < 1 for value in parsed.concurrencies):
        parser.error("requests/warmup must be non-negative and concurrency must be positive")
    raise SystemExit(asyncio.run(main(parsed)))
