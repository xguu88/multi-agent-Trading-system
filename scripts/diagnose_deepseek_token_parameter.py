"""Safely verify DeepSeek max_tokens compatibility through real HTTP calls."""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import get_settings
from scripts.diagnose_agent_llm_latency import (
    HTTPObserver,
    build_prompts,
    percentile,
    rounded,
    safe_error,
    usage_from_message,
    validate_quality,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def finish_reason(response: Any) -> str:
    metadata = getattr(response, "response_metadata", None) or {}
    return str(metadata.get("finish_reason") or "UNAVAILABLE")


def create_client(settings: Any, prompt: Any, mode: str, http_client: httpx.AsyncClient) -> ChatOpenAI:
    common = {
        "api_key": settings.llm_api_key,
        "base_url": settings.llm_base_url,
        "model": settings.llm_model,
        "temperature": prompt.temperature,
        "http_async_client": http_client,
    }
    if mode == "current":
        return ChatOpenAI(
            **common,
            max_tokens=prompt.max_tokens,
            extra_body={"thinking": {"type": "disabled"}},
        )
    return ChatOpenAI(
        **common,
        extra_body={
            "thinking": {"type": "disabled"},
            "max_tokens": prompt.max_tokens,
        },
    )


async def run_group(settings: Any, prompt: Any, mode: str, runs: int) -> list[dict[str, Any]]:
    observer = HTTPObserver()
    http_client = httpx.AsyncClient(
        event_hooks={"request": [observer.on_request], "response": [observer.on_response]}
    )
    client = create_client(settings, prompt, mode, http_client)
    records: list[dict[str, Any]] = []
    try:
        for run_id in range(1, runs + 1):
            started = time.perf_counter()
            observer.begin(started)
            record: dict[str, Any] = {
                "type": "agent_run",
                "agent": prompt.name,
                "mode": mode,
                "run_id": run_id,
                "request_start": utc_now(),
                "configured_max_tokens": prompt.max_tokens,
            }
            try:
                response = await client.ainvoke(prompt.messages)
                content = str(response.content or "")
                record.update(
                    success=True,
                    token_usage=usage_from_message(response),
                    finish_reason=finish_reason(response),
                    response_content_length=len(content),
                    quality=validate_quality(prompt, content),
                    error_type=None,
                    error_message=None,
                )
            except Exception as exc:
                error_type, error_message = safe_error(exc, settings.llm_api_key)
                record.update(
                    success=False,
                    token_usage={},
                    finish_reason="UNAVAILABLE",
                    response_content_length=0,
                    quality={"quality_pass": False},
                    error_type=error_type,
                    error_message=error_message,
                )
            record.update(
                request_end=utc_now(),
                latency_ms=rounded((time.perf_counter() - started) * 1000),
                **observer.metadata(),
            )
            records.append(record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
    finally:
        await http_client.aclose()
    return records


async def run_boundary(settings: Any, limit: int) -> dict[str, Any]:
    observer = HTTPObserver()
    http_client = httpx.AsyncClient(
        event_hooks={"request": [observer.on_request], "response": [observer.on_response]}
    )
    client = ChatOpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        temperature=0.3,
        http_async_client=http_client,
        extra_body={
            "thinking": {"type": "disabled"},
            "max_tokens": limit,
        },
    )
    started = time.perf_counter()
    observer.begin(started)
    record: dict[str, Any] = {
        "type": "boundary_run",
        "configured_max_tokens": limit,
        "request_start": utc_now(),
    }
    try:
        response = await client.ainvoke(
            [
                SystemMessage(content="你必须持续输出完整的中文编号清单，直到达到输出长度限制。"),
                HumanMessage(content="列出100条不同的电商商品运营建议，每条包含编号、标题和一句解释。"),
            ]
        )
        usage = usage_from_message(response)
        record.update(
            success=True,
            token_usage=usage,
            finish_reason=finish_reason(response),
            response_content_length=len(str(response.content or "")),
            within_limit=(
                isinstance(usage.get("completion_tokens"), int)
                and usage["completion_tokens"] <= limit
            ),
            error_type=None,
            error_message=None,
        )
    except Exception as exc:
        error_type, error_message = safe_error(exc, settings.llm_api_key)
        record.update(
            success=False,
            token_usage={},
            finish_reason="UNAVAILABLE",
            response_content_length=0,
            within_limit=False,
            error_type=error_type,
            error_message=error_message,
        )
    record.update(
        request_end=utc_now(),
        latency_ms=rounded((time.perf_counter() - started) * 1000),
        **observer.metadata(),
    )
    await http_client.aclose()
    print(json.dumps(record, ensure_ascii=False), flush=True)
    return record


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    successful = [item for item in records if item["success"]]
    latencies = [float(item["latency_ms"]) for item in successful]
    completions = [
        item["token_usage"].get("completion_tokens")
        for item in successful
        if isinstance(item["token_usage"].get("completion_tokens"), int)
    ]
    return {
        "count": len(records),
        "success_count": len(successful),
        "mean_ms": rounded(statistics.fmean(latencies)) if latencies else None,
        "p50_ms": rounded(percentile(latencies, 50)),
        "p95_ms": rounded(percentile(latencies, 95)),
        "p99_ms": rounded(percentile(latencies, 99)),
        "max_ms": rounded(max(latencies)) if latencies else None,
        "mean_completion_tokens": rounded(statistics.fmean(completions)) if completions else None,
        "max_completion_tokens": max(completions) if completions else None,
        "schema_pass_rate": (
            round(sum(item["quality"].get("schema_valid", False) for item in successful) / len(successful), 4)
            if successful else None
        ),
        "quality_pass_rate": (
            round(sum(item["quality"].get("quality_pass", False) for item in successful) / len(successful), 4)
            if successful else None
        ),
        "finish_reasons": sorted({item["finish_reason"] for item in successful}),
    }


async def main(args: argparse.Namespace) -> int:
    settings = get_settings()
    prompts = build_prompts()
    prompts["user_profile"] = replace(
        prompts["user_profile"], max_tokens=args.user_budget
    )
    prompts["marketing_copy"] = replace(
        prompts["marketing_copy"], max_tokens=args.marketing_budget
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    groups: dict[str, list[dict[str, Any]]] = {}
    all_records: list[dict[str, Any]] = []
    for mode in args.modes:
        for agent_name in args.agents:
            key = f"{agent_name}:{mode}"
            groups[key] = await run_group(settings, prompts[agent_name], mode, args.runs)
            all_records.extend(groups[key])
    boundary = await run_boundary(settings, args.boundary_limit) if args.boundary else None
    payload = {
        "type": "final_summary",
        "model": settings.llm_model,
        "groups": {key: summarize(value) for key, value in groups.items()},
        "boundary": boundary,
    }
    with output.open("w", encoding="utf-8") as handle:
        for record in all_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        if boundary:
            handle.write(json.dumps(boundary, ensure_ascii=False) + "\n")
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    output.with_suffix(".summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--agents", nargs="+", choices=["user_profile", "marketing_copy"], default=["user_profile", "marketing_copy"])
    parser.add_argument("--modes", nargs="+", choices=["current", "candidate"], default=["current", "candidate"])
    parser.add_argument("--boundary", action="store_true")
    parser.add_argument("--boundary-limit", type=int, choices=[32, 64], default=32)
    parser.add_argument("--user-budget", type=int, default=1024)
    parser.add_argument("--marketing-budget", type=int, default=2048)
    parser.add_argument("--output", default=str(ROOT / "evaluation_reports" / "deepseek_token_parameter_probe.jsonl"))
    raise SystemExit(asyncio.run(main(parser.parse_args())))
