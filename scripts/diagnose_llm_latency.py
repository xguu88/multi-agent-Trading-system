"""Compare production-equivalent ChatOpenAI latency and raw AsyncOpenAI latency.

Only safe timing/status metadata is emitted. Request headers and credentials are
never logged. The raw client uses streaming solely to expose first-token timing.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import statistics
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any

import httpx
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from openai import AsyncOpenAI

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import get_settings


PROMPT = "Reply only with OK"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def percentile(values: list[float], level: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * level / 100
    lower, upper = math.floor(rank), math.ceil(rank)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (rank - lower)


def summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    successful = [item for item in records if item["success"]]
    values = [float(item["latency_ms"]) for item in successful]
    return {
        "count": len(records),
        "success_count": len(successful),
        "response_ok_count": sum(item.get("response") == "OK" for item in records),
        "mean_ms": statistics.fmean(values) if values else 0.0,
        "min_ms": min(values) if values else 0.0,
        "max_ms": max(values) if values else 0.0,
        "p50_ms": percentile(values, 50),
        "p95_ms": percentile(values, 95),
    }


@dataclass
class HTTPObserver:
    run_started: float = 0.0
    attempts: list[dict[str, Any]] = field(default_factory=list)

    def begin_run(self, started: float) -> None:
        self.run_started = started
        self.attempts = []

    async def on_request(self, request: httpx.Request) -> None:
        self.attempts.append({
            "attempt": len(self.attempts) + 1,
            "request_start_ms": (time.perf_counter() - self.run_started) * 1000,
            "http_status": None,
            "response_headers_ms": None,
        })

    async def on_response(self, response: httpx.Response) -> None:
        if self.attempts:
            self.attempts[-1]["http_status"] = response.status_code
            self.attempts[-1]["response_headers_ms"] = (
                time.perf_counter() - self.run_started
            ) * 1000

    def metadata(self) -> dict[str, Any]:
        retry_count = max(0, len(self.attempts) - 1)
        prior_statuses = [item["http_status"] for item in self.attempts[:-1]]
        retry_reason: str | None = None
        if retry_count:
            known = [status for status in prior_statuses if status is not None]
            retry_reason = f"HTTP_{known[-1]}" if known else "UNAVAILABLE"
        return {
            "request_attempt_count": len(self.attempts),
            "retry_count": retry_count,
            "retry_reason": retry_reason,
            "http_attempts": self.attempts.copy(),
        }


def safe_error(exc: Exception, api_key: str) -> tuple[str, str]:
    # DeepSeek/OpenAI errors do not normally contain the key, but avoid dumping
    # repr/headers and keep messages on one line for safe machine-readable logs.
    message = str(exc).replace("\r", " ").replace("\n", " ")
    if api_key:
        message = message.replace(api_key, "***")
    message = re.sub(r"(https?://)[^/@\s]+@", r"\1***@", message)
    return type(exc).__name__, message


async def run_chatopenai_group(settings, runs: int, max_retries: int) -> list[dict[str, Any]]:
    observer = HTTPObserver()
    http_client = httpx.AsyncClient(event_hooks={
        "request": [observer.on_request],
        "response": [observer.on_response],
    })
    client = ChatOpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        temperature=0,
        max_tokens=16,
        max_retries=max_retries,
        http_async_client=http_client,
    )
    records: list[dict[str, Any]] = []
    try:
        for index in range(1, runs + 1):
            started_wall = utc_now()
            started = time.perf_counter()
            observer.begin_run(started)
            record: dict[str, Any] = {
                "client": "ChatOpenAI",
                "run_id": f"chat-r{max_retries}-{index}",
                "max_retries": max_retries,
                "start_time": started_wall,
            }
            try:
                response = await client.ainvoke([HumanMessage(content=PROMPT)])
                record.update(success=True, response=str(response.content).strip(),
                              error_type=None, error_message=None)
            except Exception as exc:
                error_type, error_message = safe_error(exc, settings.llm_api_key)
                record.update(success=False, response=None, error_type=error_type,
                              error_message=error_message)
            record.update(
                end_time=utc_now(),
                latency_ms=(time.perf_counter() - started) * 1000,
                **observer.metadata(),
            )
            records.append(record)
            print(json.dumps({"type": "run", **record}, ensure_ascii=False), flush=True)
    finally:
        await http_client.aclose()
    return records


async def run_raw_group(settings, runs: int) -> list[dict[str, Any]]:
    observer = HTTPObserver()
    http_client = httpx.AsyncClient(event_hooks={
        "request": [observer.on_request],
        "response": [observer.on_response],
    })
    client = AsyncOpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        max_retries=0,
        http_client=http_client,
    )
    records: list[dict[str, Any]] = []
    try:
        for index in range(1, runs + 1):
            started_wall = utc_now()
            started = time.perf_counter()
            observer.begin_run(started)
            first_chunk_ms: float | None = None
            first_content_token_ms: float | None = None
            first_model_token_ms: float | None = None
            chunks: list[str] = []
            record: dict[str, Any] = {
                "client": "AsyncOpenAI",
                "run_id": f"raw-r0-{index}",
                "max_retries": 0,
                "start_time": started_wall,
            }
            try:
                stream = await client.chat.completions.create(
                    model=settings.llm_model,
                    messages=[{"role": "user", "content": PROMPT}],
                    temperature=0,
                    max_tokens=16,
                    stream=True,
                )
                async for chunk in stream:
                    elapsed_ms = (time.perf_counter() - started) * 1000
                    if first_chunk_ms is None:
                        first_chunk_ms = elapsed_ms
                    content = chunk.choices[0].delta.content if chunk.choices else None
                    reasoning = None
                    if chunk.choices:
                        delta = chunk.choices[0].delta
                        reasoning = getattr(delta, "reasoning_content", None)
                        if reasoning is None and getattr(delta, "model_extra", None):
                            reasoning = delta.model_extra.get("reasoning_content")
                    if first_model_token_ms is None and (content or reasoning):
                        first_model_token_ms = elapsed_ms
                    if content:
                        if first_content_token_ms is None:
                            first_content_token_ms = elapsed_ms
                        chunks.append(content)
                record.update(success=True, response="".join(chunks).strip(),
                              error_type=None, error_message=None)
            except Exception as exc:
                error_type, error_message = safe_error(exc, settings.llm_api_key)
                record.update(success=False, response=None, error_type=error_type,
                              error_message=error_message)
            record.update(
                end_time=utc_now(),
                latency_ms=(time.perf_counter() - started) * 1000,
                first_chunk_ms=first_chunk_ms,
                first_content_token_ms=first_content_token_ms,
                first_model_token_ms=first_model_token_ms,
                **observer.metadata(),
            )
            records.append(record)
            print(json.dumps({"type": "run", **record}, ensure_ascii=False), flush=True)
    finally:
        await client.close()
    return records


async def run_raw_nonstream_group(settings, runs: int) -> list[dict[str, Any]]:
    observer = HTTPObserver()
    http_client = httpx.AsyncClient(event_hooks={
        "request": [observer.on_request],
        "response": [observer.on_response],
    })
    client = AsyncOpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        max_retries=0,
        http_client=http_client,
    )
    records: list[dict[str, Any]] = []
    try:
        for index in range(1, runs + 1):
            started_wall = utc_now()
            started = time.perf_counter()
            observer.begin_run(started)
            record: dict[str, Any] = {
                "client": "AsyncOpenAI-nonstream",
                "run_id": f"raw-nonstream-r0-{index}",
                "max_retries": 0,
                "start_time": started_wall,
            }
            try:
                response = await client.chat.completions.create(
                    model=settings.llm_model,
                    messages=[{"role": "user", "content": PROMPT}],
                    temperature=0,
                    max_tokens=16,
                )
                content = response.choices[0].message.content if response.choices else None
                record.update(success=True, response=(content or "").strip(),
                              error_type=None, error_message=None)
            except Exception as exc:
                error_type, error_message = safe_error(exc, settings.llm_api_key)
                record.update(success=False, response=None, error_type=error_type,
                              error_message=error_message)
            record.update(
                end_time=utc_now(),
                latency_ms=(time.perf_counter() - started) * 1000,
                **observer.metadata(),
            )
            records.append(record)
            print(json.dumps({"type": "run", **record}, ensure_ascii=False), flush=True)
    finally:
        await client.close()
    return records


async def main(runs: int, raw_only: bool = False) -> int:
    settings = get_settings()
    print(json.dumps({
        "type": "config", "base_url": settings.llm_base_url,
        "model": settings.llm_model, "key_loaded": bool(settings.llm_api_key),
        "prompt": PROMPT, "runs_per_group": runs,
    }, ensure_ascii=False), flush=True)

    groups = []
    if not raw_only:
        groups.extend([
            ("chat_max_retries_2", await run_chatopenai_group(settings, runs, 2)),
            ("chat_max_retries_0", await run_chatopenai_group(settings, runs, 0)),
        ])
    groups.extend([
        ("raw_asyncopenai_nonstream_r0", await run_raw_nonstream_group(settings, runs)),
        ("raw_asyncopenai_stream_r0", await run_raw_group(settings, runs)),
    ])
    all_success = True
    for name, records in groups:
        group_summary = summary(records)
        all_success = all_success and group_summary["success_count"] == runs
        extra: dict[str, Any] = {}
        first_tokens = [
            float(item["first_content_token_ms"])
            for item in records if item.get("first_content_token_ms") is not None
        ]
        if first_tokens:
            extra["first_content_token"] = {
                "mean_ms": statistics.fmean(first_tokens),
                "p50_ms": percentile(first_tokens, 50),
                "p95_ms": percentile(first_tokens, 95),
            }
        model_tokens = [
            float(item["first_model_token_ms"])
            for item in records if item.get("first_model_token_ms") is not None
        ]
        if model_tokens:
            extra["first_model_token"] = {
                "mean_ms": statistics.fmean(model_tokens),
                "p50_ms": percentile(model_tokens, 50),
                "p95_ms": percentile(model_tokens, 95),
            }
        print(json.dumps({"type": "summary", "group": name, **group_summary, **extra},
                         ensure_ascii=False), flush=True)
    return 0 if all_success else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--raw-only", action="store_true")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(main(max(5, args.runs), raw_only=args.raw_only)))
