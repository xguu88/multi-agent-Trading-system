"""Compare LLM timeout/retry policies using the real OpenAI SDK and mock HTTP."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import openai
from openai import AsyncOpenAI

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.schemas import AgentResult


@dataclass(frozen=True)
class Policy:
    name: str
    sdk_retries: int
    agent_retries: int
    selective_agent_retry: bool


POLICIES = {
    "A": Policy("current", 2, 1, False),
    "B": Policy("sdk_retry", 1, 0, True),
    "C": Policy("agent_retry", 0, 1, True),
}

RETRYABLE = (
    openai.RateLimitError,
    openai.InternalServerError,
    openai.APIConnectionError,
    openai.APITimeoutError,
)


def completion_response() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "mock-completion",
            "object": "chat.completion",
            "created": 0,
            "model": "deepseek-v4-flash",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )


class ScenarioTransport:
    def __init__(self, scenario: str):
        self.scenario = scenario
        self.attempts = 0

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        self.attempts += 1
        if self.scenario.startswith("normal_slow_"):
            await asyncio.sleep(float(self.scenario.rsplit("_", 1)[1]))
            return completion_response()
        recover = self.scenario.endswith("_recover") and self.attempts > 1
        if self.scenario == "normal" or recover:
            return completion_response()
        base = self.scenario.removesuffix("_recover")
        if base == "connect_timeout":
            raise httpx.ConnectTimeout("simulated connect timeout", request=request)
        if base == "read_timeout":
            raise httpx.ReadTimeout("simulated read timeout", request=request)
        if base == "connection_reset":
            raise httpx.ConnectError("simulated connection reset", request=request)
        status = int(base)
        headers = {"retry-after": "0"} if status == 429 else {}
        return httpx.Response(status, headers=headers, json={"error": {"message": f"simulated {status}", "type": "mock"}})


def retryable(exc: Exception) -> bool:
    return isinstance(exc, RETRYABLE)


async def run_case(policy: Policy, scenario: str) -> dict[str, Any]:
    scenario_transport = ScenarioTransport(scenario)
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(scenario_transport))
    client = AsyncOpenAI(
        api_key="sk-mock-not-a-secret",
        base_url="https://mock.deepseek.invalid",
        max_retries=policy.sdk_retries,
        timeout=httpx.Timeout(connect=2.0, read=8.0, write=8.0, pool=2.0),
        http_client=http_client,
    )
    started = time.perf_counter()
    agent_attempts = 0
    final_error: Exception | None = None
    success = False
    try:
        for agent_attempt in range(policy.agent_retries + 1):
            agent_attempts += 1
            try:
                await client.chat.completions.create(
                    model="deepseek-v4-flash",
                    messages=[{"role": "user", "content": "Reply OK"}],
                    extra_body={"thinking": {"type": "disabled"}, "max_tokens": 16},
                )
                success = True
                final_error = None
                break
            except Exception as exc:
                final_error = exc
                can_retry = agent_attempt < policy.agent_retries
                if policy.selective_agent_retry:
                    can_retry = can_retry and retryable(exc)
                if not can_retry:
                    break
                await asyncio.sleep(0.5)
    finally:
        await client.close()
    latency_ms = (time.perf_counter() - started) * 1000
    fallback = None if success else AgentResult(
        agent_name="diagnostic_llm",
        success=False,
        latency_ms=latency_ms,
        error=type(final_error).__name__ if final_error else "unknown",
        confidence=0.0,
    ).model_dump(mode="json")
    return {
        "policy": policy.name,
        "scenario": scenario,
        "success": success,
        "http_attempts": scenario_transport.attempts,
        "sdk_retry_count": max(0, scenario_transport.attempts - agent_attempts),
        "agent_attempts": agent_attempts,
        "agent_retry_count": max(0, agent_attempts - 1),
        "latency_ms": round(latency_ms, 3),
        "error_type": type(final_error).__name__ if final_error else None,
        "fallback": fallback,
    }


async def main(args: argparse.Namespace) -> int:
    scenarios = [
        "normal", "normal_slow_2", "normal_slow_4", "normal_slow_6",
        "connect_timeout", "read_timeout", "401", "403", "400",
        "429", "429_recover", "500", "500_recover", "502", "503", "504",
        "connection_reset",
    ]
    records = []
    for key in args.policies:
        policy = POLICIES[key]
        for scenario in scenarios:
            record = await run_case(policy, scenario)
            records.append(record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policies", nargs="+", choices=sorted(POLICIES), default=sorted(POLICIES))
    parser.add_argument("--output", default=str(ROOT / "evaluation_reports" / "llm_timeout_retry_policy_ab.json"))
    raise SystemExit(asyncio.run(main(parser.parse_args())))
