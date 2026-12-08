"""Validate the production Stage 7 timeout/retry policy with real agent prompts."""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import httpx
from langchain_openai import ChatOpenAI

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.marketing_copy_agent import MarketingCopyAgent
from agents.product_rec_agent import MOCK_PRODUCTS, SEMANTIC_CANDIDATES
from agents.user_profile_agent import UserProfileAgent
from config import get_settings
from models.schemas import UserProfile, UserSegment
from scripts.diagnose_agent_llm_latency import HTTPObserver, percentile, rounded


def _client(agent: Any, observer: HTTPObserver, http_client: httpx.AsyncClient) -> ChatOpenAI:
    settings = get_settings()
    if isinstance(agent, UserProfileAgent):
        temperature, budget = 0.3, 256
    else:
        temperature, budget = 0.9, 512
    return ChatOpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        temperature=temperature,
        timeout=httpx.Timeout(
            connect=settings.llm_connect_timeout,
            read=settings.llm_read_timeout,
            write=settings.llm_write_timeout,
            pool=settings.llm_pool_timeout,
        ),
        max_retries=settings.llm_max_retries,
        http_async_client=http_client,
        extra_body={"thinking": {"type": "disabled"}, "max_tokens": budget},
    )


async def _run_group(name: str, runs: int, products: list[Any] | None = None) -> list[dict[str, Any]]:
    observer = HTTPObserver()
    http_client = httpx.AsyncClient(
        event_hooks={"request": [observer.on_request], "response": [observer.on_response]}
    )
    if name == "user_profile":
        agent: Any = UserProfileAgent()
    else:
        agent = MarketingCopyAgent()
    agent.llm = _client(agent, observer, http_client)
    records: list[dict[str, Any]] = []
    profile = UserProfile(
        user_id="stage7-user",
        segments=[UserSegment.ACTIVE],
        preferred_categories=["手机", "耳机"],
        price_range=(0, 6000),
        rfm_score={"recency": 0.8, "frequency": 0.7, "monetary": 0.6},
        real_time_tags={"偏好": "拍照、便携"},
    )
    try:
        for run_id in range(1, runs + 1):
            observer.begin(time.perf_counter())
            if name == "user_profile":
                result = await agent.run(
                    user_id="stage7-user",
                    context={
                        "recent_views": ["手机", "耳机", "平板", "显示器"],
                        "recent_purchases": ["配件", "存储"],
                        "view_count_7d": 42,
                        "purchase_count_30d": 3,
                        "avg_order_amount": 299.0,
                        "active_hours": [20, 21, 22],
                    },
                )
                output_valid = bool(getattr(result, "profile", None))
            else:
                result = await agent.run(user_profile=profile, products=products or [])
                output_valid = len(getattr(result, "copies", [])) == len(products or [])
            metadata = observer.metadata()
            attempts = int(metadata.get("http_attempt_count") or 0)
            record = {
                "agent": name,
                "run_id": run_id,
                "success": result.success,
                "output_valid": output_valid,
                "latency_ms": rounded(result.latency_ms),
                "http_attempt_count": attempts,
                "retry_count": max(0, attempts - 1),
                "timeout_count": int("Timeout" in str(result.error or "")),
                "fallback_active": not result.success,
                "error": result.error,
            }
            records.append(record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
    finally:
        await agent.llm.root_async_client.close()
        await http_client.aclose()
    return records


def _summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    latencies = [float(item["latency_ms"]) for item in records]
    return {
        "count": len(records),
        "success_rate": round(sum(item["success"] for item in records) / len(records), 4),
        "output_valid_rate": round(sum(item["output_valid"] for item in records) / len(records), 4),
        "p50_ms": rounded(percentile(latencies, 50)),
        "p95_ms": rounded(percentile(latencies, 95)),
        "p99_ms": rounded(percentile(latencies, 99)),
        "max_ms": rounded(max(latencies)),
        "mean_ms": rounded(statistics.fmean(latencies)),
        "retry_count": sum(item["retry_count"] for item in records),
        "timeout_count": sum(item["timeout_count"] for item in records),
        "fallback_count": sum(item["fallback_active"] for item in records),
    }


async def main(args: argparse.Namespace) -> int:
    pool = [*MOCK_PRODUCTS, *SEMANTIC_CANDIDATES]
    groups = {
        "user_profile": await _run_group("user_profile", args.runs),
        "marketing_copy": await _run_group("marketing_copy", args.runs, pool[:3]),
        "marketing_copy_stress": await _run_group("marketing_copy", args.stress_runs, pool[:10]),
    }
    settings = get_settings()
    payload = {
        "policy": {
            "connect_timeout": settings.llm_connect_timeout,
            "read_timeout": settings.llm_read_timeout,
            "write_timeout": settings.llm_write_timeout,
            "pool_timeout": settings.llm_pool_timeout,
            "sdk_max_retries": settings.llm_max_retries,
            "base_agent_retries": 0,
        },
        "summaries": {name: _summary(records) for name, records in groups.items()},
        "records": groups,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload["summaries"], ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--stress-runs", type=int, default=10)
    parser.add_argument(
        "--output",
        default=str(ROOT / "evaluation_reports" / "stage7_llm_policy_validation.json"),
    )
    raise SystemExit(asyncio.run(main(parser.parse_args())))
