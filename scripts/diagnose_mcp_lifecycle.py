"""Measure one-shot versus persistent MCP stdio/session lifecycles."""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from config import get_settings


TOOL_NAME = "get_inventory_batch_stock"
ARGUMENTS = {"product_ids": ["P001", "P002", "P003"]}


def elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def summary(values: list[float]) -> dict[str, float | int]:
    return {
        "count": len(values),
        "total_ms": round(sum(values), 3),
        "mean_ms": round(statistics.fmean(values), 3),
        "p50_ms": round(percentile(values, 0.50), 3),
        "p95_ms": round(percentile(values, 0.95), 3),
        "p99_ms": round(percentile(values, 0.99), 3),
        "min_ms": round(min(values), 3),
        "max_ms": round(max(values), 3),
    }


def server_parameters() -> StdioServerParameters:
    settings = get_settings()
    path = Path(settings.mcp_server_path)
    server_path = path if path.is_absolute() else PROJECT_ROOT / path
    return StdioServerParameters(
        command=sys.executable,
        args=[str(server_path)],
        cwd=PROJECT_ROOT,
    )


async def one_shot_call(timeout: float) -> tuple[float, dict[str, float]]:
    total_started = time.perf_counter()
    transport = stdio_client(server_parameters())
    started = time.perf_counter()
    streams = await transport.__aenter__()
    spawn_ms = elapsed_ms(started)

    session = ClientSession(*streams, read_timeout_seconds=timeout)
    started = time.perf_counter()
    await session.__aenter__()
    session_enter_ms = elapsed_ms(started)
    try:
        started = time.perf_counter()
        await session.initialize()
        initialize_ms = elapsed_ms(started)

        started = time.perf_counter()
        result = await session.call_tool(TOOL_NAME, ARGUMENTS)
        call_ms = elapsed_ms(started)
        if result.is_error:
            raise RuntimeError("MCP tool returned an error")
    finally:
        started = time.perf_counter()
        await session.__aexit__(None, None, None)
        session_shutdown_ms = elapsed_ms(started)
        started = time.perf_counter()
        await transport.__aexit__(None, None, None)
        transport_shutdown_ms = elapsed_ms(started)

    return elapsed_ms(total_started), {
        "spawn_ms": round(spawn_ms, 3),
        "session_enter_ms": round(session_enter_ms, 3),
        "initialize_ms": round(initialize_ms, 3),
        "tool_ms": round(call_ms, 3),
        "session_shutdown_ms": round(session_shutdown_ms, 3),
        "transport_shutdown_ms": round(transport_shutdown_ms, 3),
    }


async def persistent_calls(calls: int, timeout: float) -> dict[str, Any]:
    total_started = time.perf_counter()
    transport = stdio_client(server_parameters())
    started = time.perf_counter()
    streams = await transport.__aenter__()
    spawn_ms = elapsed_ms(started)

    session = ClientSession(*streams, read_timeout_seconds=timeout)
    started = time.perf_counter()
    await session.__aenter__()
    session_enter_ms = elapsed_ms(started)
    try:
        started = time.perf_counter()
        await session.initialize()
        initialize_ms = elapsed_ms(started)

        call_latencies: list[float] = []
        for _ in range(calls):
            started = time.perf_counter()
            result = await session.call_tool(TOOL_NAME, ARGUMENTS)
            call_latencies.append(elapsed_ms(started))
            if result.is_error:
                raise RuntimeError("MCP tool returned an error")

        concurrent_started = time.perf_counter()
        inventory_result, product_result = await asyncio.gather(
            session.call_tool(TOOL_NAME, ARGUMENTS),
            session.call_tool(
                "search_products", {"category": "手机", "max_price": 5000}
            ),
        )
        concurrent_ms = elapsed_ms(concurrent_started)
        concurrent_ok = not inventory_result.is_error and not product_result.is_error
    finally:
        started = time.perf_counter()
        await session.__aexit__(None, None, None)
        session_shutdown_ms = elapsed_ms(started)
        started = time.perf_counter()
        await transport.__aexit__(None, None, None)
        transport_shutdown_ms = elapsed_ms(started)

    return {
        "spawn_ms": round(spawn_ms, 3),
        "session_enter_ms": round(session_enter_ms, 3),
        "initialize_ms": round(initialize_ms, 3),
        "call_latencies_ms": [round(value, 3) for value in call_latencies],
        "warm_summary": summary(call_latencies),
        "concurrent_two_tools_ms": round(concurrent_ms, 3),
        "concurrent_two_tools_success": concurrent_ok,
        "session_shutdown_ms": round(session_shutdown_ms, 3),
        "transport_shutdown_ms": round(transport_shutdown_ms, 3),
        "total_ms": round(elapsed_ms(total_started), 3),
    }


async def diagnose(calls: int) -> None:
    timeout = get_settings().mcp_timeout
    old_totals: list[float] = []
    old_breakdown: list[dict[str, float]] = []
    for run_id in range(1, calls + 1):
        total, breakdown = await one_shot_call(timeout)
        old_totals.append(total)
        old_breakdown.append(breakdown)
        print(
            json.dumps(
                {"mode": "one_shot", "run_id": run_id, "total_ms": round(total, 3), **breakdown},
                ensure_ascii=False,
            )
        )

    persistent = await persistent_calls(calls, timeout)
    print(json.dumps({"one_shot_summary": summary(old_totals)}, ensure_ascii=False))
    print(json.dumps({"persistent": persistent}, ensure_ascii=False))


async def diagnose_production_client(calls: int) -> None:
    from services.mcp_client import MCPClient

    client = MCPClient(enabled=True)
    try:
        started = time.perf_counter()
        cold_result = await client.call_tool(TOOL_NAME, ARGUMENTS)
        cold_ms = elapsed_ms(started)
        if cold_result is None:
            raise RuntimeError("Production MCPClient cold call failed")

        warm_latencies: list[float] = []
        for _ in range(calls):
            started = time.perf_counter()
            result = await client.call_tool(TOOL_NAME, ARGUMENTS)
            warm_latencies.append(elapsed_ms(started))
            if result is None:
                raise RuntimeError("Production MCPClient warm call failed")
    finally:
        started = time.perf_counter()
        await client.close()
        shutdown_ms = elapsed_ms(started)

    print(
        json.dumps(
            {
                "production_persistent_client": {
                    "cold_call_ms": round(cold_ms, 3),
                    "warm_summary": summary(warm_latencies),
                    "shutdown_ms": round(shutdown_ms, 3),
                    "server_start_count": client.start_count,
                }
            },
            ensure_ascii=False,
        )
    )


async def diagnose_agents(calls: int) -> None:
    from agents.inventory_agent import InventoryAgent
    from agents.product_rec_agent import MOCK_PRODUCTS, ProductRecAgent
    from services.mcp_client import close_shared_mcp_client, get_shared_mcp_client

    client = get_shared_mcp_client()
    if not await client.start():
        raise RuntimeError("Shared production MCPClient failed to start")
    product_agent = ProductRecAgent()
    inventory_agent = InventoryAgent()
    product_latencies: list[float] = []
    inventory_latencies: list[float] = []
    try:
        for _ in range(calls):
            started = time.perf_counter()
            result = await product_agent.run(
                user_profile=None,
                num_items=3,
                query="5000以内手机，拍照好",
            )
            product_latencies.append(elapsed_ms(started))
            if not result.success or not result.products:
                raise RuntimeError("ProductRecAgent performance call failed")

        products = MOCK_PRODUCTS[:3]
        for _ in range(calls):
            started = time.perf_counter()
            result = await inventory_agent.run(products=products)
            inventory_latencies.append(elapsed_ms(started))
            if not result.success:
                raise RuntimeError("InventoryAgent performance call failed")
    finally:
        await close_shared_mcp_client()

    print(
        json.dumps(
            {
                "agent_persistent_session": {
                    "runs": calls,
                    "product_rec": summary(product_latencies),
                    "inventory": summary(inventory_latencies),
                }
            },
            ensure_ascii=False,
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calls", type=int, default=10)
    parser.add_argument("--production-client-calls", type=int, default=0)
    parser.add_argument("--agent-calls", type=int, default=0)
    args = parser.parse_args()
    if args.calls < 2:
        parser.error("--calls must be at least 2")
    asyncio.run(diagnose(args.calls))
    if args.production_client_calls:
        if args.production_client_calls < 2:
            parser.error("--production-client-calls must be at least 2")
        asyncio.run(diagnose_production_client(args.production_client_calls))
    if args.agent_calls:
        if args.agent_calls < 2:
            parser.error("--agent-calls must be at least 2")
        asyncio.run(diagnose_agents(args.agent_calls))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
