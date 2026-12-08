"""Diagnose the production Redis fast path without FastAPI or Agent code."""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import get_settings
from services.mcp_client import MCPClient
from services.redis_inventory import RedisInventoryService


async def measure(
    name: str,
    operation: Callable[[], Awaitable[Any]],
) -> tuple[dict[str, Any], float | None]:
    started = time.perf_counter()
    try:
        result = await operation()
        latency_ms = (time.perf_counter() - started) * 1000
        record = {
            "operation": name,
            "success": True,
            "latency_ms": round(latency_ms, 3),
            "result": result,
            "error_type": None,
            "error_message": None,
        }
        return record, latency_ms
    except Exception as exc:
        latency_ms = (time.perf_counter() - started) * 1000
        record = {
            "operation": name,
            "success": False,
            "latency_ms": round(latency_ms, 3),
            "result": None,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        }
        return record, None


def percentile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def summarize(values: list[float], total: int) -> dict[str, Any]:
    return {
        "count": total,
        "success_count": len(values),
        "mean_ms": round(statistics.fmean(values), 3) if values else None,
        "p50_ms": round(percentile(values, 0.50), 3) if values else None,
        "p95_ms": round(percentile(values, 0.95), 3) if values else None,
        "p99_ms": round(percentile(values, 0.99), 3) if values else None,
        "min_ms": round(min(values), 3) if values else None,
        "max_ms": round(max(values), 3) if values else None,
    }


async def diagnose(
    host: str | None,
    runs: int,
    include_mcp: bool,
    mcp_runs: int,
) -> int:
    settings = get_settings()
    effective_host = host or settings.redis_host
    service = RedisInventoryService(
        host=effective_host,
        port=settings.redis_port,
        db=settings.redis_db,
    )
    product_ids = ["P001", "P002", "P003"]
    connection_config = service.redis.connection_pool.connection_kwargs
    print(
        json.dumps(
            {
                "config": {
                    "host": effective_host,
                    "port": settings.redis_port,
                    "db": settings.redis_db,
                    "client": "redis.asyncio",
                    "socket_connect_timeout_seconds": connection_config.get(
                        "socket_connect_timeout"
                    ),
                    "socket_timeout_seconds": connection_config.get("socket_timeout"),
                    "retry_count": 0,
                }
            },
            ensure_ascii=False,
        )
    )

    async def raw_get() -> int | None:
        value = await service.redis.get("inventory:P001")
        return int(value) if value is not None else None

    async def raw_pipeline() -> dict[str, int | None]:
        pipeline = service.redis.pipeline(transaction=False)
        for product_id in product_ids:
            pipeline.get(f"inventory:{product_id}")
        values = await pipeline.execute()
        return {
            product_id: int(value) if value is not None else None
            for product_id, value in zip(product_ids, values)
        }

    checks: list[tuple[str, Callable[[], Awaitable[Any]]]] = [
        ("ping", service.redis.ping),
        ("raw_get_P001", raw_get),
        ("service_get_stock_P001", lambda: service.get_stock("P001")),
        ("service_batch_get", lambda: service.get_batch_stock(product_ids)),
        ("pipeline_transaction_false", raw_pipeline),
    ]
    failed = False
    for name, operation in checks:
        record, _ = await measure(name, operation)
        print(json.dumps(record, ensure_ascii=False))
        failed = failed or not record["success"]

    latencies: list[float] = []
    for run_id in range(1, runs + 1):
        record, latency = await measure(
            f"batch_run_{run_id}",
            lambda: service.get_batch_stock(product_ids),
        )
        print(json.dumps(record, ensure_ascii=False))
        if latency is not None and record["result"] is not None:
            latencies.append(latency)
        else:
            failed = True
    print(json.dumps({"batch_summary": summarize(latencies, runs)}, ensure_ascii=False))

    if include_mcp:
        mcp_client = MCPClient(enabled=True)
        mcp_latencies: list[float] = []
        for run_id in range(1, mcp_runs + 1):
            record, latency = await measure(
                f"mcp_batch_run_{run_id}",
                lambda: mcp_client.call_tool(
                    "get_inventory_batch_stock", {"product_ids": product_ids}
                ),
            )
            if record["result"] is None:
                record["success"] = False
                record["error_type"] = "MCPNullResult"
                record["error_message"] = "MCP call returned no structured result"
            print(json.dumps(record, ensure_ascii=False))
            if record["success"] and latency is not None:
                mcp_latencies.append(latency)
            else:
                failed = True
        print(
            json.dumps(
                {"mcp_batch_summary": summarize(mcp_latencies, mcp_runs)},
                ensure_ascii=False,
            )
        )

    await service.redis.aclose()
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", help="Diagnostic override for localhost comparison")
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--include-mcp", action="store_true")
    parser.add_argument("--mcp-runs", type=int, default=5)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    if args.mcp_runs < 1:
        parser.error("--mcp-runs must be at least 1")
    return asyncio.run(
        diagnose(args.host, args.runs, args.include_mcp, args.mcp_runs)
    )


if __name__ == "__main__":
    raise SystemExit(main())
