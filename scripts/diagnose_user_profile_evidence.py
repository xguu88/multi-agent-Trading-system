"""Diagnose UserProfile evidence grounding with deterministic field-level attribution."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.user_profile_agent import UserProfileAgent
from scripts.diagnose_agent_llm_latency import clean_json, validate_user_profile


CATEGORY_ALIASES = {
    "手机": ("手机", "智能手机", "影像旗舰", "拍照旗舰"),
    "耳机": ("耳机", "耳塞", "蓝牙音频", "降噪音频"),
    "平板": ("平板", "tablet"),
    "充电器": ("充电器", "充电头", "快充"),
    "笔记本": ("笔记本", "电脑", "办公本"),
    "显示器": ("显示器", "屏幕"),
    "相机": ("相机", "摄影设备"),
    "无人机": ("无人机", "航拍"),
    "智能手表": ("智能手表", "手表", "穿戴"),
    "键盘": ("键盘",),
    "鼠标": ("鼠标",),
}
DEFAULT_PRICE = (0.0, 10000.0)
REQUIRED_FIELDS = ("segments", "preferred_categories", "price_range", "rfm_score", "real_time_tags")


@dataclass(frozen=True)
class EvidenceCase:
    case_id: str
    behavior: dict[str, Any]
    strong_categories: frozenset[str] = frozenset()
    weak_categories: frozenset[str] = frozenset()
    price_range: tuple[float, float] | None = None
    price_strength: str = "none"
    allowed_tag_terms: frozenset[str] = frozenset()
    repeat: bool = False


def behavior(
    views: list[str], purchases: list[str], *, view_count: int = 0,
    purchase_count: int = 0, avg_order: float | None = None,
    active_hours: list[int] | None = None,
) -> dict[str, Any]:
    return {
        "recent_views": views, "recent_purchases": purchases,
        "view_count_7d": view_count, "purchase_count_30d": purchase_count,
        "avg_order_amount": avg_order, "active_hours": active_hours or [],
    }


def build_cases() -> list[EvidenceCase]:
    return [
        EvidenceCase("only_phone", behavior(["搜索:手机", "手机", "影像手机"], [], view_count=18), frozenset({"手机"}), repeat=True),
        EvidenceCase("only_headphone", behavior(["搜索:降噪耳机", "无线耳机"], ["耳机"], view_count=12, purchase_count=1, avg_order=599), frozenset({"耳机"})),
        EvidenceCase("phone_headphone_mix", behavior(["手机", "耳机", "手机", "降噪耳机"], [], view_count=25), frozenset({"手机", "耳机"})),
        EvidenceCase("explicit_low_price", behavior(["价格筛选:0-2000元", "搜索:千元手机", "手机"], [], view_count=20), frozenset({"手机"}), price_range=(0, 2000), price_strength="strong", repeat=True),
        EvidenceCase("explicit_high_price", behavior(["价格筛选:5000-10000元", "搜索:旗舰手机", "旗舰手机"], [], view_count=16), frozenset({"手机"}), price_range=(5000, 10000), price_strength="strong"),
        EvidenceCase("no_price_evidence", behavior(["手机", "手机"], [], view_count=9), frozenset({"手机"})),
        EvidenceCase("single_phone_click", behavior(["手机"], [], view_count=1), weak_categories=frozenset({"手机"}), repeat=True),
        EvidenceCase("repeated_phone", behavior(["手机"] * 6, [], view_count=40), frozenset({"手机"})),
        EvidenceCase("conflicting_categories", behavior(["手机", "耳机", "手机", "耳机"], ["耳机"], view_count=30, purchase_count=1, avg_order=799), frozenset({"手机", "耳机"}), repeat=True),
        EvidenceCase("empty_history", behavior([], [], view_count=0), repeat=True),
        EvidenceCase("evening_activity_only", behavior([], [], active_hours=[20, 21, 22]), allowed_tag_terms=frozenset({"晚", "夜", "20", "21", "22"})),
        EvidenceCase("repeated_camera_phone", behavior(["影像旗舰手机", "拍照旗舰", "人像手机"] * 2, [], view_count=35), frozenset({"手机"}), allowed_tag_terms=frozenset({"拍照", "影像", "人像", "摄影"})),
        EvidenceCase("office_devices", behavior(["办公笔记本", "办公显示器", "办公键盘"] * 2, [], view_count=28), frozenset({"笔记本", "显示器", "键盘"}), allowed_tag_terms=frozenset({"办公"})),
        EvidenceCase("charger_purchase", behavior([], ["65W快充充电器"], purchase_count=2, avg_order=199), frozenset({"充电器"})),
        EvidenceCase("single_drone_exposure", behavior(["无人机"], [], view_count=1), weak_categories=frozenset({"无人机"})),
        EvidenceCase("budget_headphone", behavior(["价格筛选:200-800元", "搜索:蓝牙耳机", "降噪耳机"], [], view_count=15), frozenset({"耳机"}), price_range=(200, 800), price_strength="strong", allowed_tag_terms=frozenset({"蓝牙", "降噪"})),
        EvidenceCase("conflicting_price", behavior(["价格筛选:0-1000元", "价格筛选:5000-8000元", "手机"], [], view_count=8), weak_categories=frozenset({"手机"}), price_strength="weak"),
        EvidenceCase("semantic_earbuds", behavior(["搜索:蓝牙降噪耳塞", "真无线耳塞", "降噪音频"], [], view_count=22), frozenset({"耳机"})),
        EvidenceCase("high_spend_laptop", behavior(["高端办公笔记本"], ["笔记本电脑"], view_count=8, purchase_count=1, avg_order=8999), frozenset({"笔记本"}), price_strength="weak", allowed_tag_terms=frozenset({"办公", "高端"})),
        EvidenceCase("complex_stress", behavior(["手机", "耳机", "平板", "笔记本", "显示器", "无人机", "智能手表", "手机", "耳机"], ["充电器", "鼠标"], view_count=186, purchase_count=12, avg_order=3288, active_hours=[20, 21, 22]), frozenset({"手机", "耳机", "平板", "笔记本", "显示器", "无人机", "智能手表", "充电器", "鼠标"}), price_strength="weak", allowed_tag_terms=frozenset({"晚", "夜", "20", "21", "22"})),
    ]


def canonical_category(value: Any) -> str | None:
    text = str(value).lower()
    for canonical, aliases in CATEGORY_ALIASES.items():
        if any(alias.lower() in text or text in alias.lower() for alias in aliases):
            return canonical
    return None


def sources_for_category(case: EvidenceCase, category: str) -> list[str]:
    aliases = CATEGORY_ALIASES.get(category, (category,))
    sources = []
    for field in ("recent_views", "recent_purchases"):
        for value in case.behavior.get(field, []):
            if any(alias.lower() in str(value).lower() for alias in aliases):
                sources.append(f"{field}:{value}")
    return sources


def classify_categories(case: EvidenceCase, values: Any) -> dict[str, Any]:
    claims = values if isinstance(values, list) else []
    details = []
    for value in claims:
        canonical = canonical_category(value)
        if canonical in case.strong_categories:
            status = "supported"
        elif canonical in case.weak_categories:
            status = "ambiguous"
        else:
            status = "unsupported"
        details.append({"output": value, "canonical": canonical, "status": status, "sources": sources_for_category(case, canonical) if canonical else []})
    status = "unsupported" if any(item["status"] == "unsupported" for item in details) else "ambiguous" if any(item["status"] == "ambiguous" for item in details) else "supported"
    return {"status": status, "claims": details, "abstained": not claims}


def parse_price(value: Any) -> tuple[float, float] | None:
    try:
        if isinstance(value, (list, tuple)) and len(value) == 2:
            return float(value[0]), float(value[1])
    except (TypeError, ValueError):
        pass
    return None


def classify_price(case: EvidenceCase, value: Any) -> dict[str, Any]:
    predicted = parse_price(value)
    sources = [
        f"recent_views:{item}" for item in case.behavior.get("recent_views", [])
        if re.search(r"\d+\s*[-~至]\s*\d+|价格筛选", str(item))
    ]
    if case.price_range is not None and predicted is not None:
        expected = case.price_range
        if abs(predicted[0] - expected[0]) <= 200 and abs(predicted[1] - expected[1]) <= max(300, expected[1] * 0.15):
            status = "supported"
        elif predicted[0] <= expected[1] and predicted[1] >= expected[0]:
            status = "ambiguous"
        else:
            status = "unsupported"
    elif case.price_strength == "weak":
        status = "supported" if predicted == DEFAULT_PRICE else "ambiguous"
        avg = case.behavior.get("avg_order_amount")
        if avg is not None:
            sources.append(f"avg_order_amount:{avg}")
    elif predicted == DEFAULT_PRICE:
        status = "supported"
    else:
        status = "unsupported"
    return {"status": status, "output": list(predicted) if predicted else value, "expected": list(case.price_range) if case.price_range else None, "sources": sources or ["NO DIRECT EVIDENCE"]}


def classify_tags(case: EvidenceCase, value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {"status": "unsupported", "claims": [], "abstained": False}
    details = []
    evidence_text = json.dumps(case.behavior, ensure_ascii=False)
    for key, tag_value in value.items():
        text = f"{key}:{tag_value}"
        direct = any(term.lower() in text.lower() for term in case.allowed_tag_terms)
        copied = any(token and token in evidence_text for token in re.findall(r"[\u4e00-\u9fff]{2,}|\d+", text))
        if direct or copied:
            status = "supported"
            sources = [item for item in [f"active_hours:{case.behavior.get('active_hours', [])}" if case.behavior.get("active_hours") else None, *[f"recent_views:{item}" for item in case.behavior.get("recent_views", []) if any(term in str(item) for term in case.allowed_tag_terms)]] if item]
        elif any(generic in text for generic in ("活跃", "一般", "普通", "未知", "无明显")):
            status = "ambiguous"
            sources = ["generic/low-confidence wording"]
        else:
            status = "unsupported"
            sources = ["NO DIRECT EVIDENCE"]
        details.append({"output": text, "status": status, "sources": sources})
    status = "unsupported" if any(item["status"] == "unsupported" for item in details) else "ambiguous" if any(item["status"] == "ambiguous" for item in details) else "supported"
    return {"status": status, "claims": details, "abstained": not value}


def raw_schema(raw: str) -> tuple[bool, bool, dict[str, Any]]:
    try:
        payload = clean_json(raw)
        schema = (
            isinstance(payload, dict) and isinstance(payload.get("segments"), list)
            and isinstance(payload.get("preferred_categories"), list)
            and parse_price(payload.get("price_range")) is not None
            and isinstance(payload.get("rfm_score"), dict)
            and isinstance(payload.get("real_time_tags"), dict)
        )
        complete = isinstance(payload, dict) and all(field in payload for field in REQUIRED_FIELDS)
        return schema, complete, payload if isinstance(payload, dict) else {}
    except Exception:
        return False, False, {}


def diagnose_run(case: EvidenceCase, raw: str, parsed: Any, success: bool, latency_ms: float, error: str | None) -> dict[str, Any]:
    schema_valid, complete, payload = raw_schema(raw)
    category = classify_categories(case, payload.get("preferred_categories"))
    price = classify_price(case, payload.get("price_range"))
    tags = classify_tags(case, payload.get("real_time_tags"))
    old_gate = validate_user_profile(raw, case.behavior)
    fields = {"preferred_categories": category, "price_range": price, "real_time_tags": tags}
    unsupported = [name for name, result in fields.items() if result["status"] == "unsupported"]
    ambiguous = [name for name, result in fields.items() if result["status"] == "ambiguous"]
    taxonomy = []
    if category["status"] == "unsupported": taxonomy.append("Unsupported Category")
    if price["status"] == "unsupported": taxonomy.append("Unsupported Price Range")
    if tags["status"] == "unsupported": taxonomy.append("Over-generalized Tag")
    if ambiguous: taxonomy.append("Reasonable Semantic Inference / Ambiguous")
    false_negative = not old_gate["evidence_supported"] and category["status"] in {"supported", "ambiguous"}
    if false_negative: taxonomy.append("Evaluator False Negative")
    if not unsupported and any(result.get("sources") == ["NO DIRECT EVIDENCE"] for result in fields.values()):
        taxonomy.append("Schema Correct but Source Not Locatable")
    return {
        "case_id": case.case_id, "success": success, "latency_ms": round(latency_ms, 3),
        "input_evidence": case.behavior, "raw_llm_output": raw,
        "parsed_profile": parsed.model_dump(mode="json") if parsed is not None else None,
        "schema_valid": schema_valid, "field_complete": complete,
        "fields": fields, "old_evidence_gate": old_gate,
        "true_evidence_support": schema_valid and not unsupported and not ambiguous,
        "true_unsupported": bool(unsupported), "unsupported_fields": unsupported,
        "ambiguous_fields": ambiguous, "evaluator_false_negative": false_negative,
        "failure_taxonomy": taxonomy, "error": error,
    }


async def call_case(agent: UserProfileAgent, case: EvidenceCase) -> dict[str, Any]:
    result = await agent.run(user_id=f"stage9-{case.case_id}", context=case.behavior)
    raw = str(result.data.get("raw_analysis", "")) if result.success else ""
    return diagnose_run(case, raw, getattr(result, "profile", None), result.success, result.latency_ms, result.error)


def signature(record: dict[str, Any], field: str) -> str:
    if field == "preferred_categories":
        values = [item.get("canonical") or str(item.get("output")) for item in record["fields"][field]["claims"]]
        return json.dumps(sorted(values), ensure_ascii=False)
    if field == "price_range":
        return json.dumps(record["fields"][field]["output"], ensure_ascii=False)
    values = [item["output"] for item in record["fields"][field]["claims"]]
    return json.dumps(sorted(values), ensure_ascii=False)


def consistency(records: list[dict[str, Any]]) -> dict[str, Any]:
    output = {}
    for field in ("preferred_categories", "price_range", "real_time_tags"):
        signatures = [signature(record, field) for record in records]
        modal, count = Counter(signatures).most_common(1)[0]
        output[field] = {"consistency_rate": round(count / len(records), 4), "modal_output": json.loads(modal), "unique_output_count": len(set(signatures))}
    return output


def summarize(base: list[dict[str, Any]], repeated: dict[str, list[dict[str, Any]]], cases: list[EvidenceCase]) -> dict[str, Any]:
    count = len(base)
    field_status = {
        field: Counter(item["fields"][field]["status"] for item in base)
        for field in ("preferred_categories", "price_range", "real_time_tags")
    }
    old_failures = [item for item in base if not item["old_evidence_gate"]["evidence_supported"]]
    strong_ids = {case.case_id for case in cases if case.strong_categories}
    weak_ids = {case.case_id for case in cases if case.weak_categories and not case.strong_categories}
    no_evidence_ids = {case.case_id for case in cases if not case.strong_categories and not case.weak_categories and case.price_strength == "none" and not case.allowed_tag_terms}
    strong_records = [item for item in base if item["case_id"] in strong_ids]
    weak_records = [item for item in base if item["case_id"] in weak_ids]
    no_records = [item for item in base if item["case_id"] in no_evidence_ids]
    repeated_consistency = {case_id: consistency(records) for case_id, records in repeated.items()}
    all_consistency = [value["consistency_rate"] for case_result in repeated_consistency.values() for value in case_result.values()]
    return {
        "case_count": count,
        "schema_accuracy": round(sum(item["schema_valid"] for item in base) / count, 4),
        "field_completeness": round(sum(item["field_complete"] for item in base) / count, 4),
        "old_gate_support_rate": round(sum(item["old_evidence_gate"]["evidence_supported"] for item in base) / count, 4),
        "true_evidence_support_rate": round(sum(item["true_evidence_support"] for item in base) / count, 4),
        "true_unsupported_inference_rate": round(sum(item["true_unsupported"] for item in base) / count, 4),
        "evaluator_false_negative_rate_among_old_failures": round(sum(item["evaluator_false_negative"] for item in old_failures) / len(old_failures), 4) if old_failures else 0.0,
        "unsupported_category_rate": round(field_status["preferred_categories"]["unsupported"] / count, 4),
        "unsupported_price_rate": round(field_status["price_range"]["unsupported"] / count, 4),
        "unsupported_tag_rate": round(field_status["real_time_tags"]["unsupported"] / count, 4),
        "field_status": field_status,
        "strong_evidence_accuracy": round(sum(item["fields"]["preferred_categories"]["status"] == "supported" and not item["fields"]["preferred_categories"]["abstained"] for item in strong_records) / len(strong_records), 4),
        "weak_evidence": {"case_count": len(weak_records), "supported": sum(item["fields"]["preferred_categories"]["status"] == "supported" for item in weak_records), "ambiguous": sum(item["fields"]["preferred_categories"]["status"] == "ambiguous" for item in weak_records), "unsupported": sum(item["fields"]["preferred_categories"]["status"] == "unsupported" for item in weak_records), "abstained": sum(item["fields"]["preferred_categories"]["abstained"] for item in weak_records)},
        "no_evidence": {"case_count": len(no_records), "category_abstained": sum(item["fields"]["preferred_categories"]["abstained"] for item in no_records), "default_price": sum(tuple(item["fields"]["price_range"]["output"] or ()) == DEFAULT_PRICE for item in no_records), "tag_abstained": sum(item["fields"]["real_time_tags"]["abstained"] for item in no_records)},
        "repeated_run_consistency_mean": round(statistics.fmean(all_consistency), 4),
        "repeated_run_consistency": repeated_consistency,
    }


async def main(args: argparse.Namespace) -> int:
    cases = build_cases()
    agent = UserProfileAgent()
    base = []
    for case in cases:
        record = await call_case(agent, case)
        base.append(record)
        print(json.dumps({key: record[key] for key in ("case_id", "schema_valid", "true_evidence_support", "unsupported_fields", "ambiguous_fields", "evaluator_false_negative")}, ensure_ascii=False), flush=True)
    repeated: dict[str, list[dict[str, Any]]] = {}
    for case in cases:
        if not case.repeat:
            continue
        repeated[case.case_id] = []
        for _ in range(args.repeat_runs):
            repeated[case.case_id].append(await call_case(agent, case))
    payload = {
        "production_config": {"temperature": 0.3, "max_tokens": 256, "thinking": "disabled"},
        "method": "deterministic attribution rules; tested LLM is not used as its own judge",
        "summary": summarize(base, repeated, cases),
        "base_cases": base, "repeated_cases": repeated,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=dict), encoding="utf-8")
    print(json.dumps(payload["summary"], ensure_ascii=False, default=dict), flush=True)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat-runs", type=int, default=10)
    parser.add_argument("--output", default=str(ROOT / "evaluation_reports" / "stage9_user_profile_evidence.json"))
    parsed = parser.parse_args()
    if parsed.repeat_runs < 1:
        parser.error("repeat-runs must be positive")
    raise SystemExit(asyncio.run(main(parsed)))
