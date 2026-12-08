"""Profile real UserProfile/MarketingCopy prompts against DeepSeek.

This diagnostic bypasses Agents, FastAPI, LangGraph, Redis, and MCP while
reusing the production prompt text and ChatOpenAI configuration. It never
prints credentials, authorization headers, or full model responses.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import statistics
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from openai import AsyncOpenAI

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.marketing_copy_agent import (
    COPY_OUTPUT_INSTRUCTION,
    FORBIDDEN_WORDS,
    PROMPT_TEMPLATES,
)
from agents.product_rec_agent import SEMANTIC_CANDIDATES
from agents.user_profile_agent import SYSTEM_PROMPT
from config import get_settings
from models.schemas import UserSegment


SAFE_REQUEST_ID_HEADERS = (
    "x-request-id",
    "x-ds-request-id",
    "request-id",
    "cf-ray",
)
ALLOWED_SEGMENTS = {item.value for item in UserSegment}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def percentile(values: list[float], level: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = (len(ordered) - 1) * level / 100
    lower, upper = math.floor(rank), math.ceil(rank)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (rank - lower)


def rounded(value: float | None) -> float | None:
    return round(value, 3) if value is not None else None


def safe_error(exc: Exception, api_key: str) -> tuple[str, str]:
    message = str(exc).replace("\r", " ").replace("\n", " ")
    if api_key:
        message = message.replace(api_key, "***")
    message = re.sub(r"(https?://)[^/@\s]+@", r"\1***@", message)
    return type(exc).__name__, message[:1000]


@dataclass
class HTTPObserver:
    run_started: float = 0.0
    attempts: list[dict[str, Any]] = field(default_factory=list)

    def begin(self, started: float) -> None:
        self.run_started = started
        self.attempts = []

    async def on_request(self, request: httpx.Request) -> None:
        safe_parameters: dict[str, Any] = {}
        try:
            body = json.loads(request.content)
            for key in (
                "model",
                "max_tokens",
                "max_completion_tokens",
                "temperature",
                "stream",
                "reasoning_effort",
                "thinking",
            ):
                if key in body:
                    safe_parameters[key] = body[key]
        except Exception:
            safe_parameters = {"request_body": "UNAVAILABLE"}
        self.attempts.append(
            {
                "attempt": len(self.attempts) + 1,
                "request_start_ms": rounded(
                    (time.perf_counter() - self.run_started) * 1000
                ),
                "response_headers_ms": None,
                "http_status": None,
                "request_id": None,
                "safe_request_parameters": safe_parameters,
            }
        )

    async def on_response(self, response: httpx.Response) -> None:
        if not self.attempts:
            return
        attempt = self.attempts[-1]
        attempt["response_headers_ms"] = rounded(
            (time.perf_counter() - self.run_started) * 1000
        )
        attempt["http_status"] = response.status_code
        attempt["request_id"] = next(
            (
                response.headers.get(name)
                for name in SAFE_REQUEST_ID_HEADERS
                if response.headers.get(name)
            ),
            None,
        )

    def metadata(self) -> dict[str, Any]:
        statuses = [item["http_status"] for item in self.attempts]
        return {
            "http_attempt_count": len(self.attempts),
            "retry_count": max(0, len(self.attempts) - 1),
            "http_status": statuses[-1] if statuses else None,
            "request_id": next(
                (item["request_id"] for item in reversed(self.attempts) if item["request_id"]),
                None,
            ),
            "http_attempts": [dict(item) for item in self.attempts],
        }


@dataclass(frozen=True)
class AgentPrompt:
    name: str
    messages: list[BaseMessage]
    openai_messages: list[dict[str, str]]
    temperature: float
    max_tokens: int
    evidence: dict[str, Any]

    @property
    def prompt_character_length(self) -> int:
        return sum(len(str(message.content)) for message in self.messages)


def build_prompts() -> dict[str, AgentPrompt]:
    behavior = {
        "user_id": "llm_latency_eval_user",
        "recent_views": ["手机", "耳机", "平板"],
        "recent_purchases": ["充电器"],
        "view_count_7d": 25,
        "purchase_count_30d": 3,
        "avg_order_amount": 299.0,
        "active_hours": [20, 21, 22],
    }
    user_human = (
        "用户ID: llm_latency_eval_user\n行为数据: "
        + json.dumps(behavior, ensure_ascii=False)
    )
    user_messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_human),
    ]

    products = SEMANTIC_CANDIDATES[:3]
    system = PROMPT_TEMPLATES[UserSegment.ACTIVE] + COPY_OUTPUT_INSTRUCTION
    product_info = "\n".join(
        f"- ID:{p.product_id} 名称:{p.name} 类目:{p.category} 价格:¥{p.price} 标签:{','.join(p.tags)}"
        for p in products
    )
    marketing_human = f"商品列表:\n{product_info}"
    marketing_messages = [
        SystemMessage(content=system),
        HumanMessage(content=marketing_human),
    ]

    return {
        "user_profile": AgentPrompt(
            name="user_profile",
            messages=user_messages,
            openai_messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_human},
            ],
            temperature=0.3,
            max_tokens=1024,
            evidence=behavior,
        ),
        "marketing_copy": AgentPrompt(
            name="marketing_copy",
            messages=marketing_messages,
            openai_messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": marketing_human},
            ],
            temperature=0.9,
            max_tokens=2048,
            evidence={
                "products": [product.model_dump(mode="json") for product in products]
            },
        ),
    }


def clean_json(raw: str) -> Any:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0]
        if cleaned.startswith("json\n"):
            cleaned = cleaned[5:]
    return json.loads(cleaned)


def validate_user_profile(raw: str, evidence: dict[str, Any]) -> dict[str, bool]:
    try:
        payload = clean_json(raw)
        schema_valid = (
            isinstance(payload, dict)
            and isinstance(payload.get("segments"), list)
            and all(item in ALLOWED_SEGMENTS for item in payload["segments"])
            and isinstance(payload.get("preferred_categories"), list)
            and isinstance(payload.get("price_range"), list)
            and len(payload["price_range"]) == 2
            and all(isinstance(item, (int, float)) for item in payload["price_range"])
            and isinstance(payload.get("rfm_score"), dict)
            and isinstance(payload.get("real_time_tags"), dict)
        )
        evidence_categories = {
            *evidence.get("recent_views", []),
            *evidence.get("recent_purchases", []),
        }
        preferred = payload.get("preferred_categories", []) if isinstance(payload, dict) else []
        evidence_supported = all(
            any(category in str(item) or str(item) in category for item in evidence_categories)
            for category in preferred
        )
    except Exception:
        schema_valid = False
        evidence_supported = False
    return {
        "schema_valid": schema_valid,
        "evidence_supported": evidence_supported,
        "quality_pass": schema_valid and evidence_supported,
    }


def validate_marketing(raw: str, evidence: dict[str, Any]) -> dict[str, bool]:
    products = {item["product_id"]: item for item in evidence["products"]}
    try:
        payload = clean_json(raw)
        schema_valid = (
            isinstance(payload, list)
            and len(payload) == len(products)
            and all(
                isinstance(item, dict)
                and isinstance(item.get("product_id"), str)
                and isinstance(item.get("copy"), str)
                for item in payload
            )
        )
        ids = [item.get("product_id") for item in payload] if isinstance(payload, list) else []
        product_coverage = set(ids) == set(products) and len(ids) == len(set(ids))
        readable = all(
            10 <= len(item.get("copy", "")) <= 100
            and bool(re.search(r"[\u4e00-\u9fff]", item.get("copy", "")))
            for item in payload
        ) if isinstance(payload, list) else False
        fact_consistent = True
        for item in payload if isinstance(payload, list) else []:
            product = products.get(item.get("product_id"))
            if product is None:
                fact_consistent = False
                continue
            copy = item.get("copy", "")
            stated_prices = re.findall(r"(?:¥|￥)\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*元", copy)
            prices = [float(left or right) for left, right in stated_prices]
            if prices and any(price != float(product["price"]) for price in prices):
                fact_consistent = False
            if re.search(r"库存\s*\d+", copy):
                fact_consistent = False
        forbidden_clean = not any(
            word in item.get("copy", "")
            for item in payload if isinstance(payload, list)
            for word in FORBIDDEN_WORDS
        )
    except Exception:
        schema_valid = product_coverage = readable = fact_consistent = forbidden_clean = False
    return {
        "schema_valid": schema_valid,
        "product_coverage": product_coverage,
        "readable": readable,
        "fact_consistent": fact_consistent,
        "forbidden_clean": forbidden_clean,
        "quality_pass": all(
            (schema_valid, product_coverage, readable, fact_consistent, forbidden_clean)
        ),
    }


def validate_quality(prompt: AgentPrompt, raw: str) -> dict[str, bool]:
    if prompt.name == "user_profile":
        return validate_user_profile(raw, prompt.evidence)
    return validate_marketing(raw, prompt.evidence)


def usage_from_message(response: Any) -> dict[str, Any]:
    usage = getattr(response, "usage_metadata", None) or {}
    metadata = getattr(response, "response_metadata", None) or {}
    token_usage = metadata.get("token_usage") or {}
    input_tokens = usage.get("input_tokens", token_usage.get("prompt_tokens"))
    output_tokens = usage.get("output_tokens", token_usage.get("completion_tokens"))
    total_tokens = usage.get("total_tokens", token_usage.get("total_tokens"))
    details = token_usage.get("completion_tokens_details") or {}
    return {
        "prompt_tokens": input_tokens if input_tokens is not None else "UNAVAILABLE",
        "completion_tokens": output_tokens if output_tokens is not None else "UNAVAILABLE",
        "total_tokens": total_tokens if total_tokens is not None else "UNAVAILABLE",
        "reasoning_tokens": details.get("reasoning_tokens", "UNAVAILABLE"),
    }


def reasoning_from_message(response: Any) -> str:
    additional = getattr(response, "additional_kwargs", None) or {}
    metadata = getattr(response, "response_metadata", None) or {}
    return str(
        additional.get("reasoning_content")
        or metadata.get("reasoning_content")
        or ""
    )


class JsonlWriter:
    def __init__(self, path: Path):
        self.path = path
        self.handle = path.open("w", encoding="utf-8")

    def write(self, item: dict[str, Any]) -> None:
        line = json.dumps(item, ensure_ascii=False)
        self.handle.write(line + "\n")
        self.handle.flush()
        print(line, flush=True)

    def close(self) -> None:
        self.handle.close()


async def run_chatopenai_group(
    settings: Any,
    prompt: AgentPrompt,
    mode: str,
    runs: int,
    writer: JsonlWriter,
) -> list[dict[str, Any]]:
    observer = HTTPObserver()
    http_client = httpx.AsyncClient(
        event_hooks={"request": [observer.on_request], "response": [observer.on_response]}
    )
    extra_body = {"thinking": {"type": "disabled"}} if mode == "non_reasoning" else None
    client = ChatOpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        temperature=prompt.temperature,
        max_tokens=prompt.max_tokens,
        http_async_client=http_client,
        extra_body=extra_body,
    )
    underlying_retries = getattr(getattr(client, "root_async_client", None), "max_retries", "UNAVAILABLE")
    records: list[dict[str, Any]] = []
    try:
        for run_id in range(1, runs + 1):
            started = time.perf_counter()
            observer.begin(started)
            record: dict[str, Any] = {
                "type": "run",
                "client": "ChatOpenAI",
                "agent": prompt.name,
                "mode": mode,
                "run_id": run_id,
                "request_start": utc_now(),
                "prompt_character_length": prompt.prompt_character_length,
                "configured_max_tokens": prompt.max_tokens,
                "temperature": prompt.temperature,
                "sdk_max_retries": underlying_retries,
            }
            try:
                response = await client.ainvoke(prompt.messages)
                content = str(response.content or "")
                reasoning = reasoning_from_message(response)
                record.update(
                    success=True,
                    error_type=None,
                    error_message=None,
                    response_content_length=len(content),
                    reasoning_content_length=len(reasoning),
                    token_usage=usage_from_message(response),
                    quality=validate_quality(prompt, content),
                )
            except Exception as exc:
                error_type, error_message = safe_error(exc, settings.llm_api_key)
                record.update(
                    success=False,
                    error_type=error_type,
                    error_message=error_message,
                    response_content_length=0,
                    reasoning_content_length=0,
                    token_usage={
                        "prompt_tokens": "UNAVAILABLE",
                        "completion_tokens": "UNAVAILABLE",
                        "total_tokens": "UNAVAILABLE",
                        "reasoning_tokens": "UNAVAILABLE",
                    },
                    quality={"quality_pass": False},
                )
            record.update(
                request_end=utc_now(),
                total_latency_ms=rounded((time.perf_counter() - started) * 1000),
                **observer.metadata(),
            )
            records.append(record)
            writer.write(record)
    finally:
        await http_client.aclose()
    return records


async def run_stream_group(
    settings: Any,
    prompt: AgentPrompt,
    mode: str,
    runs: int,
    writer: JsonlWriter,
) -> list[dict[str, Any]]:
    observer = HTTPObserver()
    http_client = httpx.AsyncClient(
        event_hooks={"request": [observer.on_request], "response": [observer.on_response]}
    )
    client = AsyncOpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        max_retries=2,
        http_client=http_client,
    )
    extra_body = {"thinking": {"type": "disabled"}} if mode == "non_reasoning" else None
    records: list[dict[str, Any]] = []
    try:
        for run_id in range(1, runs + 1):
            started = time.perf_counter()
            observer.begin(started)
            first_chunk_ms = first_reasoning_ms = first_content_ms = None
            reasoning_parts: list[str] = []
            content_parts: list[str] = []
            usage: Any = None
            response_id = None
            record: dict[str, Any] = {
                "type": "stream_run",
                "client": "AsyncOpenAI-stream",
                "agent": prompt.name,
                "mode": mode,
                "run_id": run_id,
                "request_start": utc_now(),
                "prompt_character_length": prompt.prompt_character_length,
            }
            try:
                stream = await client.chat.completions.create(
                    model=settings.llm_model,
                    messages=prompt.openai_messages,
                    temperature=prompt.temperature,
                    max_tokens=prompt.max_tokens,
                    stream=True,
                    stream_options={"include_usage": True},
                    extra_body=extra_body,
                )
                async for chunk in stream:
                    now_ms = (time.perf_counter() - started) * 1000
                    first_chunk_ms = first_chunk_ms or now_ms
                    response_id = response_id or getattr(chunk, "id", None)
                    usage = getattr(chunk, "usage", None) or usage
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    content = getattr(delta, "content", None) or ""
                    reasoning = getattr(delta, "reasoning_content", None)
                    if reasoning is None:
                        reasoning = (getattr(delta, "model_extra", None) or {}).get(
                            "reasoning_content", ""
                        )
                    if reasoning:
                        first_reasoning_ms = first_reasoning_ms or now_ms
                        reasoning_parts.append(reasoning)
                    if content:
                        first_content_ms = first_content_ms or now_ms
                        content_parts.append(content)
                content_text = "".join(content_parts)
                reasoning_text = "".join(reasoning_parts)
                usage_dict = usage.model_dump() if usage is not None else {}
                completion_details = usage_dict.get("completion_tokens_details") or {}
                record.update(
                    success=True,
                    error_type=None,
                    error_message=None,
                    response_content_length=len(content_text),
                    reasoning_content_length=len(reasoning_text),
                    token_usage={
                        "prompt_tokens": usage_dict.get("prompt_tokens", "UNAVAILABLE"),
                        "completion_tokens": usage_dict.get("completion_tokens", "UNAVAILABLE"),
                        "total_tokens": usage_dict.get("total_tokens", "UNAVAILABLE"),
                        "reasoning_tokens": completion_details.get(
                            "reasoning_tokens", "UNAVAILABLE"
                        ),
                    },
                    quality=validate_quality(prompt, content_text),
                )
            except Exception as exc:
                error_type, error_message = safe_error(exc, settings.llm_api_key)
                record.update(
                    success=False,
                    error_type=error_type,
                    error_message=error_message,
                    response_content_length=len("".join(content_parts)),
                    reasoning_content_length=len("".join(reasoning_parts)),
                    token_usage={
                        "prompt_tokens": "UNAVAILABLE",
                        "completion_tokens": "UNAVAILABLE",
                        "total_tokens": "UNAVAILABLE",
                        "reasoning_tokens": "UNAVAILABLE",
                    },
                    quality={"quality_pass": False},
                )
            total_ms = (time.perf_counter() - started) * 1000
            metadata = observer.metadata()
            header_ms = (
                metadata["http_attempts"][-1]["response_headers_ms"]
                if metadata["http_attempts"] else None
            )
            first_model_ms = first_reasoning_ms or first_content_ms
            record.update(
                request_end=utc_now(),
                total_latency_ms=rounded(total_ms),
                response_headers_ms=header_ms,
                first_chunk_ms=rounded(first_chunk_ms),
                first_reasoning_token_ms=rounded(first_reasoning_ms),
                first_content_token_ms=rounded(first_content_ms),
                first_model_token_ms=rounded(first_model_ms),
                generation_ms=rounded(total_ms - first_model_ms) if first_model_ms else None,
                content_generation_ms=rounded(total_ms - first_content_ms) if first_content_ms else None,
                response_id=response_id,
                **metadata,
            )
            records.append(record)
            writer.write(record)
    finally:
        await client.close()
    return records


def correlation(records: list[dict[str, Any]], field: str) -> float | str:
    pairs = [
        (float(item["total_latency_ms"]), float(item[field]))
        for item in records
        if item.get("success") and isinstance(item.get(field), (int, float))
    ]
    if len(pairs) < 3 or len({right for _, right in pairs}) < 2:
        return "UNAVAILABLE_CONSTANT_OR_INSUFFICIENT"
    left = [item[0] for item in pairs]
    right = [item[1] for item in pairs]
    left_mean, right_mean = statistics.fmean(left), statistics.fmean(right)
    numerator = sum((x - left_mean) * (y - right_mean) for x, y in pairs)
    denominator = math.sqrt(
        sum((x - left_mean) ** 2 for x in left)
        * sum((y - right_mean) ** 2 for y in right)
    )
    return round(numerator / denominator, 4) if denominator else "UNAVAILABLE_CONSTANT"


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    successful = [item for item in records if item["success"]]
    values = [float(item["total_latency_ms"]) for item in successful]
    p95 = percentile(values, 95)
    slow = [item for item in successful if p95 is not None and item["total_latency_ms"] > p95]
    extreme = [item for item in successful if item["total_latency_ms"] > 30000]
    return {
        "count": len(records),
        "success_count": len(successful),
        "mean_ms": rounded(statistics.fmean(values)) if values else None,
        "p50_ms": rounded(percentile(values, 50)),
        "p90_ms": rounded(percentile(values, 90)),
        "p95_ms": rounded(p95),
        "p99_ms": rounded(percentile(values, 99)),
        "max_ms": rounded(max(values)) if values else None,
        "tail_rate_gt_10s": round(sum(value > 10000 for value in values) / len(values), 4) if values else None,
        "tail_rate_gt_20s": round(sum(value > 20000 for value in values) / len(values), 4) if values else None,
        "tail_rate_gt_30s": round(sum(value > 30000 for value in values) / len(values), 4) if values else None,
        "retry_request_count": sum(item.get("retry_count", 0) > 0 for item in records),
        "quality_pass_rate": round(
            sum(item.get("quality", {}).get("quality_pass", False) for item in successful)
            / len(successful), 4
        ) if successful else None,
        "latency_output_length_correlation": correlation(successful, "response_content_length"),
        "latency_reasoning_length_correlation": correlation(successful, "reasoning_content_length"),
        "slow_requests": [
            {
                "run_id": item["run_id"],
                "latency_ms": item["total_latency_ms"],
                "attempts": item["http_attempt_count"],
                "response_length": item["response_content_length"],
                "reasoning_length": item["reasoning_content_length"],
                "token_usage": item["token_usage"],
                "request_id": item.get("request_id"),
            }
            for item in slow
        ],
        "extreme_tail_cases": [
            {
                "run_id": item["run_id"],
                "latency_ms": item["total_latency_ms"],
                "attempts": item["http_attempt_count"],
                "response_length": item["response_content_length"],
                "reasoning_length": item["reasoning_content_length"],
                "token_usage": item["token_usage"],
                "request_id": item.get("request_id"),
            }
            for item in extreme
        ],
    }


def summarize_stream(records: list[dict[str, Any]]) -> dict[str, Any]:
    result = summarize(records)
    for field in (
        "response_headers_ms",
        "first_model_token_ms",
        "first_reasoning_token_ms",
        "first_content_token_ms",
        "generation_ms",
        "content_generation_ms",
    ):
        values = [
            float(item[field])
            for item in records
            if item.get("success") and isinstance(item.get(field), (int, float))
        ]
        result[field] = {
            "mean_ms": rounded(statistics.fmean(values)) if values else None,
            "p50_ms": rounded(percentile(values, 50)),
            "p95_ms": rounded(percentile(values, 95)),
            "max_ms": rounded(max(values)) if values else None,
        }
    return result


async def main(args: argparse.Namespace) -> int:
    settings = get_settings()
    prompts = build_prompts()
    output = Path(args.output) if args.output else ROOT / "evaluation_reports" / (
        "agent_llm_latency_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".jsonl"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = JsonlWriter(output)
    groups: dict[str, list[dict[str, Any]]] = {}
    stream_groups: dict[str, list[dict[str, Any]]] = {}
    try:
        writer.write(
            {
                "type": "config",
                "base_url": settings.llm_base_url,
                "model": settings.llm_model,
                "key_loaded": bool(settings.llm_api_key),
                "production_timeout": None,
                "production_chatopenai_max_retries": "OpenAI SDK default (2)",
                "base_agent_max_attempts": 2,
                "runs": args.runs,
                "stream_runs": args.stream_runs,
                "prompts": {
                    name: {
                        "character_length": prompt.prompt_character_length,
                        "temperature": prompt.temperature,
                        "max_tokens": prompt.max_tokens,
                    }
                    for name, prompt in prompts.items()
                },
            }
        )
        for mode in args.modes:
            for agent_name in args.agents:
                prompt = prompts[agent_name]
                key = f"{agent_name}:{mode}"
                groups[key] = await run_chatopenai_group(
                    settings, prompt, mode, args.runs, writer
                )
                if args.stream_runs:
                    stream_groups[key] = await run_stream_group(
                        settings, prompt, mode, args.stream_runs, writer
                    )

        summary_payload = {
            "type": "final_summary",
            "output": str(output),
            "groups": {name: summarize(records) for name, records in groups.items()},
            "stream_groups": {
                name: summarize_stream(records)
                for name, records in stream_groups.items()
            },
        }
        writer.write(summary_payload)
        summary_path = output.with_suffix(".summary.json")
        summary_path.write_text(
            json.dumps(summary_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"summary_path={summary_path}", flush=True)
    finally:
        writer.close()
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--stream-runs", type=int, default=5)
    parser.add_argument(
        "--agents",
        nargs="+",
        choices=("user_profile", "marketing_copy"),
        default=["user_profile", "marketing_copy"],
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("default", "non_reasoning"),
        default=["default", "non_reasoning"],
    )
    parser.add_argument("--output")
    parsed = parser.parse_args()
    if parsed.runs < 1 or parsed.stream_runs < 0:
        parser.error("--runs must be >=1 and --stream-runs must be >=0")
    raise SystemExit(asyncio.run(main(parsed)))
