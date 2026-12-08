"""Run real DeepSeek token-budget A/B tests with varied production prompts."""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.marketing_copy_agent import COPY_OUTPUT_INSTRUCTION, PROMPT_TEMPLATES
from agents.product_rec_agent import MOCK_PRODUCTS, SEMANTIC_CANDIDATES
from agents.user_profile_agent import SYSTEM_PROMPT
from config import get_settings
from models.schemas import UserSegment
from scripts.diagnose_agent_llm_latency import (
    AgentPrompt,
    HTTPObserver,
    percentile,
    rounded,
    safe_error,
    usage_from_message,
    validate_quality,
)


@dataclass(frozen=True)
class BudgetCase:
    case_id: str
    agent: str
    prompt: AgentPrompt
    stress: bool = False


def _user_case(case_id: str, behavior: dict[str, Any], *, stress: bool = False) -> BudgetCase:
    human = f"用户ID: {case_id}\n行为数据: {json.dumps(behavior, ensure_ascii=False)}"
    messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=human)]
    prompt = AgentPrompt(
        name="user_profile",
        messages=messages,
        openai_messages=[],
        temperature=0.3,
        max_tokens=0,
        evidence=behavior,
    )
    return BudgetCase(case_id, "user_profile", prompt, stress)


def _marketing_case(case_id: str, products: list[Any], *, stress: bool = False) -> BudgetCase:
    system = PROMPT_TEMPLATES[UserSegment.ACTIVE] + COPY_OUTPUT_INSTRUCTION
    product_info = "\n".join(
        f"- ID:{p.product_id} 名称:{p.name} 类目:{p.category} 价格:¥{p.price} 标签:{','.join(p.tags)}"
        for p in products
    )
    messages = [SystemMessage(content=system), HumanMessage(content=f"商品列表:\n{product_info}")]
    prompt = AgentPrompt(
        name="marketing_copy",
        messages=messages,
        openai_messages=[],
        temperature=0.9,
        max_tokens=0,
        evidence={"products": [product.model_dump(mode="json") for product in products]},
    )
    return BudgetCase(case_id, "marketing_copy", prompt, stress)


def build_cases() -> list[BudgetCase]:
    common = {
        "purchase_count_30d": 0,
        "avg_order_amount": 0.0,
        "active_hours": [],
    }
    user_cases = [
        _user_case("user_no_history", {**common, "recent_views": [], "recent_purchases": [], "view_count_7d": 0}),
        _user_case("user_price_preference", {**common, "recent_views": ["百元耳机", "千元手机"], "recent_purchases": ["充电器"], "view_count_7d": 18, "budget_range": [500, 3000]}),
        _user_case("user_multi_category", {**common, "recent_views": ["手机", "耳机", "平板", "显示器"], "recent_purchases": ["配件", "存储"], "view_count_7d": 42}),
        _user_case("user_realtime_tags", {**common, "recent_views": ["手机", "无人机"], "recent_purchases": ["耳机"], "view_count_7d": 55, "active_hours": [7, 12, 20, 21, 22], "search_terms": ["拍照", "长焦", "航拍", "便携"], "realtime_events": ["收藏P016", "加购P017", "比较P018"]}),
        _user_case("user_complex_stress", {"recent_views": ["手机", "耳机", "平板", "笔记本", "显示器", "无人机", "穿戴", "游戏机"], "recent_purchases": ["充电器", "鼠标", "SSD", "耳机"], "view_count_7d": 186, "purchase_count_30d": 12, "avg_order_amount": 3288.5, "active_hours": list(range(6, 24)), "search_terms": ["拍照", "旗舰", "性价比", "办公", "游戏", "便携", "健康"], "realtime_events": [f"event_{index}" for index in range(20)], "device_context": {"platform": "mobile", "city": "上海", "membership": "VIP"}}, stress=True),
    ]

    pool = [*MOCK_PRODUCTS, *SEMANTIC_CANDIDATES]
    marketing_cases = [
        _marketing_case("marketing_single", pool[:1]),
        _marketing_case("marketing_three", pool[:3]),
        _marketing_case("marketing_long_fields", [pool[15], pool[16], pool[17]]),
        _marketing_case("marketing_multi_selling_points", pool[3:8]),
        _marketing_case("marketing_ten_stress", pool[:10], stress=True),
    ]
    return [*user_cases, *marketing_cases]


def _finish_reason(response: Any) -> str:
    return str((getattr(response, "response_metadata", None) or {}).get("finish_reason") or "UNAVAILABLE")


async def run_group(
    settings: Any,
    cases: list[BudgetCase],
    budget: int,
    runs_per_case: int,
) -> list[dict[str, Any]]:
    observer = HTTPObserver()
    http_client = httpx.AsyncClient(
        event_hooks={"request": [observer.on_request], "response": [observer.on_response]}
    )
    client = ChatOpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        temperature=cases[0].prompt.temperature,
        http_async_client=http_client,
        extra_body={"thinking": {"type": "disabled"}, "max_tokens": budget},
    )
    records: list[dict[str, Any]] = []
    try:
        for case in cases:
            for run_id in range(1, runs_per_case + 1):
                started = time.perf_counter()
                observer.begin(started)
                record: dict[str, Any] = {
                    "type": "run",
                    "agent": case.agent,
                    "case_id": case.case_id,
                    "stress": case.stress,
                    "budget": budget,
                    "run_id": run_id,
                    "prompt_character_length": case.prompt.prompt_character_length,
                }
                try:
                    response = await client.ainvoke(case.prompt.messages)
                    content = str(response.content or "")
                    quality = validate_quality(case.prompt, content)
                    usage = usage_from_message(response)
                    finish = _finish_reason(response)
                    completion = usage.get("completion_tokens")
                    record.update(
                        latency_ms=rounded((time.perf_counter() - started) * 1000),
                        success=True,
                        finish_reason=finish,
                        token_usage=usage,
                        response_char_length=len(content),
                        schema_valid=quality.get("schema_valid", False),
                        required_fields_complete=quality.get("schema_valid", False),
                        evidence_supported=quality.get("evidence_supported", "N/A"),
                        factual_consistency=quality.get("fact_consistent", "N/A"),
                        readable=quality.get("readable", "N/A"),
                        quality_pass=quality.get("quality_pass", False),
                        within_budget=isinstance(completion, int) and completion <= budget,
                        error_type=None,
                        error_message=None,
                    )
                except Exception as exc:
                    error_type, error_message = safe_error(exc, settings.llm_api_key)
                    record.update(
                        latency_ms=rounded((time.perf_counter() - started) * 1000),
                        success=False,
                        finish_reason="UNAVAILABLE",
                        token_usage={},
                        response_char_length=0,
                        schema_valid=False,
                        required_fields_complete=False,
                        evidence_supported=False if case.agent == "user_profile" else "N/A",
                        factual_consistency=False if case.agent == "marketing_copy" else "N/A",
                        readable=False if case.agent == "marketing_copy" else "N/A",
                        quality_pass=False,
                        within_budget=False,
                        error_type=error_type,
                        error_message=error_message,
                    )
                record.update(**observer.metadata())
                records.append(record)
                print(json.dumps(record, ensure_ascii=False), flush=True)
    finally:
        await http_client.aclose()
    return records


def _rate(records: list[dict[str, Any]], field: str) -> float | str:
    values = [item[field] for item in records if isinstance(item.get(field), bool)]
    return round(sum(values) / len(values), 4) if values else "N/A"


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    successful = [item for item in records if item["success"]]
    latencies = [float(item["latency_ms"]) for item in successful]
    prompt_tokens = [item["token_usage"].get("prompt_tokens") for item in successful if isinstance(item["token_usage"].get("prompt_tokens"), int)]
    completion_tokens = [item["token_usage"].get("completion_tokens") for item in successful if isinstance(item["token_usage"].get("completion_tokens"), int)]
    return {
        "count": len(records),
        "success_rate": round(len(successful) / len(records), 4) if records else None,
        "mean_ms": rounded(statistics.fmean(latencies)) if latencies else None,
        "p50_ms": rounded(percentile(latencies, 50)),
        "p95_ms": rounded(percentile(latencies, 95)),
        "p99_ms": rounded(percentile(latencies, 99)),
        "max_ms": rounded(max(latencies)) if latencies else None,
        "mean_prompt_tokens": rounded(statistics.fmean(prompt_tokens)) if prompt_tokens else None,
        "mean_completion_tokens": rounded(statistics.fmean(completion_tokens)) if completion_tokens else None,
        "p95_completion_tokens": rounded(percentile([float(value) for value in completion_tokens], 95)),
        "max_completion_tokens": max(completion_tokens) if completion_tokens else None,
        "schema_pass_rate": _rate(successful, "schema_valid"),
        "required_fields_rate": _rate(successful, "required_fields_complete"),
        "evidence_support_rate": _rate(successful, "evidence_supported"),
        "factual_consistency_rate": _rate(successful, "factual_consistency"),
        "readability_rate": _rate(successful, "readable"),
        "quality_pass_rate": _rate(successful, "quality_pass"),
        "length_finish_count": sum(item["finish_reason"] == "length" for item in successful),
        "schema_fail_count": sum(not item["schema_valid"] for item in successful),
        "over_budget_count": sum(not item["within_budget"] for item in successful),
        "case_summary": {
            case_id: {
                "count": len(group),
                "stress": group[0]["stress"],
                "schema_pass_rate": _rate(group, "schema_valid"),
                "quality_pass_rate": _rate(group, "quality_pass"),
                "length_finish_count": sum(item["finish_reason"] == "length" for item in group),
                "max_completion_tokens": max(
                    (item["token_usage"].get("completion_tokens", 0) for item in group),
                    default=0,
                ),
            }
            for case_id in sorted({item["case_id"] for item in records})
            for group in [[item for item in records if item["case_id"] == case_id]]
        },
    }


async def main(args: argparse.Namespace) -> int:
    settings = get_settings()
    cases = build_cases()
    budgets = {"user_profile": [1024, 256], "marketing_copy": [2048, 512]}
    groups: dict[str, list[dict[str, Any]]] = {}
    for agent, values in budgets.items():
        agent_cases = [case for case in cases if case.agent == agent]
        for budget in values:
            groups[f"{agent}:{budget}"] = await run_group(
                settings, agent_cases, budget, args.runs_per_case
            )
    summary = {"groups": {key: summarize(value) for key, value in groups.items()}}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for group in groups.values():
            for record in group:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.write(json.dumps({"type": "final_summary", **summary}, ensure_ascii=False) + "\n")
    output.with_suffix(".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"type": "final_summary", **summary}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-per-case", type=int, default=4)
    parser.add_argument("--output", default=str(ROOT / "evaluation_reports" / "token_budget_ab_stage6.jsonl"))
    raise SystemExit(asyncio.run(main(parser.parse_args())))
