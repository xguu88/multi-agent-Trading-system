"""Validate connect/read timeout candidates against real DeepSeek requests."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx
from langchain_openai import ChatOpenAI

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import get_settings
from scripts.diagnose_agent_llm_latency import HTTPObserver, usage_from_message, validate_quality
from scripts.diagnose_token_budget_ab import build_cases


def finish_reason(response: Any) -> str:
    return str((getattr(response, "response_metadata", None) or {}).get("finish_reason") or "UNAVAILABLE")


async def call_case(case: Any, connect: float, read: float, max_retries: int) -> dict[str, Any]:
    settings = get_settings()
    observer = HTTPObserver()
    http_client = httpx.AsyncClient(event_hooks={"request": [observer.on_request], "response": [observer.on_response]})
    budget = 256 if case.agent == "user_profile" else 512
    client = ChatOpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        temperature=case.prompt.temperature,
        timeout=httpx.Timeout(connect=connect, read=read, write=read, pool=connect),
        max_retries=max_retries,
        http_async_client=http_client,
        extra_body={"thinking": {"type": "disabled"}, "max_tokens": budget},
    )
    started = time.perf_counter()
    observer.begin(started)
    record = {"agent": case.agent, "case_id": case.case_id, "connect_timeout": connect, "read_timeout": read, "sdk_max_retries": max_retries}
    try:
        response = await client.ainvoke(case.prompt.messages)
        content = str(response.content or "")
        record.update(success=True, latency_ms=round((time.perf_counter() - started) * 1000, 3), finish_reason=finish_reason(response), token_usage=usage_from_message(response), quality=validate_quality(case.prompt, content), error_type=None)
    except Exception as exc:
        record.update(success=False, latency_ms=round((time.perf_counter() - started) * 1000, 3), finish_reason="UNAVAILABLE", token_usage={}, quality={"quality_pass": False}, error_type=type(exc).__name__)
    record.update(**observer.metadata())
    await client.root_async_client.close()
    await http_client.aclose()
    return record


async def main(args: argparse.Namespace) -> int:
    cases = build_cases()
    user = next(case for case in cases if case.case_id == "user_multi_category")
    stress = next(case for case in cases if case.case_id == "marketing_ten_stress")
    records = []
    for connect in (1.0, 2.0, 3.0):
        record = await call_case(user, connect, 8.0, 0)
        records.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
    for read in (6.0, 8.0, 10.0):
        for _ in range(args.stress_runs):
            record = await call_case(stress, 2.0, read, 0)
            records.append(record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stress-runs", type=int, default=3)
    parser.add_argument("--output", default=str(ROOT / "evaluation_reports" / "llm_timeout_candidates.json"))
    raise SystemExit(asyncio.run(main(parser.parse_args())))
