"""Measure serialized persistent MCP queue behavior without changing production code."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from mcp import Client

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.mcp_client import MCPClient


TOOLS = [
    ("get_inventory_batch_stock", {"product_ids": ["P001", "P002", "P003"]}),
    ("search_products", {"category": "手机", "max_price": 5000}),
    ("health_check", {}),
]


def percentile(values: list[float], percent: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * percent / 100
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return values[lower]
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def summary(values: list[float]) -> dict[str, float | None]:
    return {
        "mean_ms": round(statistics.fmean(values), 3) if values else None,
        "p50_ms": round(percentile(values, 50), 3) if values else None,
        "p95_ms": round(percentile(values, 95), 3) if values else None,
        "p99_ms": round(percentile(values, 99), 3) if values else None,
        "min_ms": round(min(values), 3) if values else None,
        "max_ms": round(max(values), 3) if values else None,
    }


async def measure_group(client: MCPClient, concurrency: int, mixed: bool, spans: list[dict[str, Any]]) -> dict[str, Any]:
    spans.clear()
    gate = asyncio.Event()

    async def invoke(index: int) -> dict[str, Any]:
        tool_name, arguments = TOOLS[index % len(TOOLS)] if mixed else TOOLS[0]
        await gate.wait()
        started = time.perf_counter()
        result = await client.call_tool(tool_name, arguments)
        ended = time.perf_counter()
        return {
            "index": index + 1, "tool": tool_name, "started": started, "ended": ended,
            "latency_ms": (ended - started) * 1000, "success": result is not None,
        }

    tasks = [asyncio.create_task(invoke(index)) for index in range(concurrency)]
    await asyncio.sleep(0)
    wall_start = time.perf_counter()
    gate.set()
    calls = await asyncio.gather(*tasks)
    wall_ms = (time.perf_counter() - wall_start) * 1000

    ordered_calls = sorted(calls, key=lambda item: item["started"])
    ordered_spans = sorted(spans, key=lambda item: item["started"])
    for position, call in enumerate(ordered_calls):
        call["queue_position"] = position + 1
        if position < len(ordered_spans):
            span = ordered_spans[position]
            call["queue_wait_ms"] = max(0.0, (span["started"] - call["started"]) * 1000)
            call["tool_execution_ms"] = (span["ended"] - span["started"]) * 1000
        else:
            call["queue_wait_ms"] = None
            call["tool_execution_ms"] = None
        call.pop("started")
        call.pop("ended")

    latencies = [float(item["latency_ms"]) for item in ordered_calls]
    waits = [float(item["queue_wait_ms"]) for item in ordered_calls if item["queue_wait_ms"] is not None]
    executions = [float(item["tool_execution_ms"]) for item in ordered_calls if item["tool_execution_ms"] is not None]
    return {
        "mode": "mixed" if mixed else "inventory_batch",
        "concurrency": concurrency,
        "total_wall_ms": round(wall_ms, 3),
        "throughput_calls_per_second": round(concurrency / (wall_ms / 1000), 3),
        "success_rate": round(sum(item["success"] for item in ordered_calls) / concurrency, 4),
        "latency": summary(latencies),
        "queue_wait": summary(waits),
        "tool_execution": summary(executions),
        "calls": ordered_calls,
    }


async def main(args: argparse.Namespace) -> int:
    spans: list[dict[str, Any]] = []
    original = Client.call_tool

    async def observed_call_tool(self, *call_args, **call_kwargs):
        started = time.perf_counter()
        try:
            return await original(self, *call_args, **call_kwargs)
        finally:
            spans.append({"started": started, "ended": time.perf_counter()})

    Client.call_tool = observed_call_tool
    client = MCPClient(enabled=True, timeout=args.timeout)
    try:
        if not await client.start():
            raise RuntimeError("MCP persistent session failed to start")
        cold_started = time.perf_counter()
        cold_result = await client.call_tool(*TOOLS[0])
        cold_ms = (time.perf_counter() - cold_started) * 1000
        for _ in range(args.warmup):
            await client.call_tool(*TOOLS[0])
        results = []
        for mixed in (False, True):
            for concurrency in args.concurrencies:
                result = await measure_group(client, concurrency, mixed, spans)
                results.append(result)
                print(json.dumps({key: value for key, value in result.items() if key != "calls"}, ensure_ascii=False), flush=True)
        payload = {
            "cold_call_ms": round(cold_ms, 3), "cold_success": cold_result is not None,
            "warmup_calls": args.warmup, "session_start_count": client.start_count,
            "results": results,
        }
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0
    finally:
        await client.close()
        Client.call_tool = original


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--concurrencies", nargs="+", type=int, default=[1, 5, 10, 20])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--output", default=str(ROOT / "evaluation_reports" / "stage8_mcp_concurrency.json"))
    parsed = parser.parse_args()
    if any(value < 1 for value in parsed.concurrencies):
        parser.error("concurrency must be positive")
    raise SystemExit(asyncio.run(main(parsed)))
