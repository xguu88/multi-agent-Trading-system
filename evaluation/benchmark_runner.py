from __future__ import annotations

import asyncio
import json
import platform
import re
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import get_settings
from evaluation.benchmark_utils import DATASET_VERSION, top_failures
from evaluation.evaluators.inventory_benchmark_evaluator import InventoryBenchmarkEvaluator
from evaluation.evaluators.marketing_benchmark_evaluator import MarketingBenchmarkEvaluator
from evaluation.evaluators.order_benchmark_evaluator import OrderBenchmarkEvaluator
from evaluation.evaluators.recommendation_benchmark_evaluator import RecommendationBenchmarkEvaluator
from evaluation.evaluators.robustness_benchmark_evaluator import RobustnessBenchmarkEvaluator
from evaluation.evaluators.tool_call_benchmark_evaluator import ToolCallBenchmarkEvaluator
from evaluation.evaluators.user_profile_benchmark_evaluator import UserProfileBenchmarkEvaluator

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "evaluation_reports"

SUITES = {
    "recommendation": [RecommendationBenchmarkEvaluator],
    "quality": [UserProfileBenchmarkEvaluator, MarketingBenchmarkEvaluator],
    "reliability": [ToolCallBenchmarkEvaluator, InventoryBenchmarkEvaluator, OrderBenchmarkEvaluator, RobustnessBenchmarkEvaluator],
}


def _read_json(name: str) -> dict[str, Any]:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def performance_from_history() -> dict[str, Any]:
    stage7 = _read_json("stage7_timeout_retry_baseline.json")
    stage8 = _read_json("stage8_load_test.json")
    rows = []
    for entry in stage8["results"]:
        summary = entry["summary"]
        rows.append({
            "endpoint": entry["endpoint"], "concurrency": entry["concurrency"],
            "rps": summary["throughput_rps"], "p50_ms": summary["p50_ms"],
            "p95_ms": summary["p95_ms"], "p99_ms": summary["p99_ms"],
            "success_rate": summary["business_success_rate"],
        })
    c20 = {row["endpoint"]: row for row in rows if row["concurrency"] == 20}
    return {
        "source": ["stage7_timeout_retry_baseline.json", "stage8_load_test.json", "stage8_mcp_concurrency.json"],
        "small_sample_percentile_note": "Stage 7 E2E percentiles are based on 20 measured runs; P99 is descriptive only.",
        "e2e": stage7["e2e"], "concurrency": rows, "concurrency_20": c20,
        "mcp": _read_json("stage8_mcp_concurrency.json"),
    }


def run_regression() -> dict[str, Any]:
    completed = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q"], cwd=ROOT, capture_output=True, text=True)
    output = completed.stdout + completed.stderr
    passed = int((re.search(r"(\d+) passed", output) or [None, "0"])[1])
    failed = int((re.search(r"(\d+) failed", output) or [None, "0"])[1])
    skipped = int((re.search(r"(\d+) skipped", output) or [None, "0"])[1])
    denominator = passed + failed
    return {"passed": passed, "failed": failed, "skipped": skipped, "pass_rate": passed / denominator if denominator else 0.0,
            "exit_code": completed.returncode, "summary_tail": "\n".join(output.strip().splitlines()[-5:])}


def environment() -> dict[str, Any]:
    settings = get_settings()
    return {
        "python_version": platform.python_version(), "os": platform.platform(),
        "model": settings.llm_model, "thinking": "disabled",
        "token_budget": {"user_profile": 256, "marketing_copy": 512},
        "temperature": {"user_profile": 0.3, "marketing_copy": 0.9},
        "redis": {"host": settings.redis_host, "port": settings.redis_port, "db": settings.redis_db},
        "mcp_enabled": settings.mcp_enabled, "dataset_version": DATASET_VERSION,
        "api_key_recorded": False,
    }


def scorecard(payload: dict[str, Any]) -> dict[str, Any]:
    suites = {suite["name"]: suite["metrics"] for suite in payload.get("suites", [])}
    rec = suites.get("recommendation", {})
    profile = suites.get("user_profile", {})
    tools = suites.get("tool_call", {})
    inventory = suites.get("inventory", {})
    order = suites.get("order", {})
    marketing = suites.get("marketing", {})
    robustness = suites.get("robustness", {})
    perf = payload.get("performance", {})
    e2e = perf.get("e2e", {})
    c20 = perf.get("concurrency_20", {})
    return {
        "recommendation_precision": rec.get("precision"), "recommendation_recall": rec.get("recall"), "recommendation_f1": rec.get("f1"),
        **{key: rec.get(key) for key in ("precision_at_1", "precision_at_3", "precision_at_5", "recall_at_1", "recall_at_3", "recall_at_5", "hit_rate_at_3", "hit_rate_at_5", "ndcg_at_3", "ndcg_at_5", "hard_constraint_accuracy", "no_match_accuracy")},
        "user_profile_schema_accuracy": profile.get("schema_accuracy"), "user_profile_field_accuracy": profile.get("field_accuracy"),
        "evidence_support_rate": profile.get("evidence_support_rate"), "unsupported_inference_rate": profile.get("unsupported_inference_rate"),
        "tool_selection_accuracy": tools.get("tool_selection_accuracy"), "tool_argument_exact_match": tools.get("argument_exact_match"),
        "tool_argument_field_accuracy": tools.get("argument_field_accuracy"), "inventory_value_accuracy": inventory.get("inventory_value_accuracy"),
        "order_transaction_consistency": order.get("transaction_consistency_rate"), "oversell_prevention_rate": order.get("oversell_prevention_rate"),
        "marketing_factual_accuracy": marketing.get("factual_accuracy"), "fallback_success_rate": robustness.get("fallback_success_rate"),
        "recovery_success_rate": robustness.get("recovery_success_rate"), "regression_pass_rate": payload.get("regression", {}).get("pass_rate"),
        "recommend_p50_ms": e2e.get("recommend", {}).get("p50_ms"), "recommend_p95_ms": e2e.get("recommend", {}).get("p95_ms"), "recommend_p99_ms": e2e.get("recommend", {}).get("p99_ms"),
        "graph_p50_ms": e2e.get("graph", {}).get("p50_ms"), "graph_p95_ms": e2e.get("graph", {}).get("p95_ms"), "graph_p99_ms": e2e.get("graph", {}).get("p99_ms"),
        "concurrency20_rps": c20.get("recommend", {}).get("rps"), "concurrency20_success_rate": c20.get("recommend", {}).get("success_rate"),
    }


def fmt(value: Any, percent: bool = True) -> str:
    if value is None: return "UNAVAILABLE"
    if isinstance(value, float) and percent: return f"{value * 100:.2f}%"
    return str(value)


def markdown(payload: dict[str, Any]) -> str:
    sc = payload["scorecard"]
    lines = ["# Multi-Agent Final Benchmark Report", "", f"- Dataset Version: `{DATASET_VERSION}`", f"- Generated At: `{payload['generated_at']}`", f"- Deterministic/quality cases: **{payload['dataset']['total_cases']}**", "- Benchmark scope: **the frozen production suites remain independent from the RAG retrieval benchmark**", "",
             "## Final Scorecard", "", "| Metric | Result |", "|---|---:|"]
    for key, value in sc.items():
        is_latency_or_rps = key.endswith("_ms") or key.endswith("_rps")
        lines.append(f"| {key} | {fmt(value, not is_latency_or_rps)} |")
    lines += ["", "## Dataset", "", "| Suite | Cases | Ground Truth |", "|---|---:|---|"]
    for name, item in payload["dataset"]["suites"].items(): lines.append(f"| {name} | {item['case_count']} | {item['ground_truth_source']} |")
    lines += ["", "## Performance (machine-read Stage 7 / Stage 8)", "", "Stage 7 uses 20 measured requests after warmup; its P99 is a small-sample descriptive percentile. Stage 8 throughput uses completed requests divided by wall-clock seconds.", "", "| Endpoint | P50 | P95 | P99 | Success |", "|---|---:|---:|---:|---:|"]
    for endpoint in ("recommend", "graph"):
        item = payload.get("performance", {}).get("e2e", {}).get(endpoint, {})
        lines.append(f"| {endpoint} | {item.get('p50_ms', 'UNAVAILABLE')} ms | {item.get('p95_ms', 'UNAVAILABLE')} ms | {item.get('p99_ms', 'UNAVAILABLE')} ms | {fmt(item.get('success_rate'))} |")
    source_load = _read_json("stage8_load_test.json") if (REPORTS / "stage8_load_test.json").exists() else {}
    source_c1 = next((item for item in source_load.get("results", []) if item["endpoint"] == "recommend" and item["concurrency"] == 1), {})
    agent_latency = source_c1.get("summary", {}).get("agent_latency", {})
    lines += ["", "### Agent latency breakdown (Stage 8, concurrency 1)", "", "| Agent | P50 | P95 | P99 |", "|---|---:|---:|---:|"]
    for agent, values in agent_latency.items():
        lines.append(f"| {agent} | {values.get('p50_ms')} ms | {values.get('p95_ms')} ms | {values.get('p99_ms')} ms |")
    mcp = payload.get("performance", {}).get("mcp", {})
    warm = next((item for item in mcp.get("results", []) if item.get("mode") == "inventory_batch" and item.get("concurrency") == 1), {})
    lines += ["", "### MCP cold/warm", "", f"- Cold call: {mcp.get('cold_call_ms', 'UNAVAILABLE')} ms (success={mcp.get('cold_success', 'UNAVAILABLE')})", f"- Warm P50: {warm.get('latency', {}).get('p50_ms', 'UNAVAILABLE')} ms", f"- Warm P95: {warm.get('latency', {}).get('p95_ms', 'UNAVAILABLE')} ms", f"- Session starts: {mcp.get('session_start_count', 'UNAVAILABLE')}"]
    lines += ["", "### Concurrency scaling", "", "| Endpoint | Concurrency | RPS | P95 | Success |", "|---|---:|---:|---:|---:|"]
    for item in payload.get("performance", {}).get("concurrency", []): lines.append(f"| {item['endpoint']} | {item['concurrency']} | {item['rps']} | {item['p95_ms']} ms | {fmt(item['success_rate'])} |")
    lines += ["", "## Top Failed Cases", ""]
    failed_any = False
    for suite in payload["suites"]:
        failures = suite.get("top_failed_cases", [])
        if not failures: continue
        failed_any = True
        lines += [f"### {suite['name']}", ""]
        for case in failures: lines.append(f"- `{case['case_id']}` — {case['failure_reason']}  Expected: `{json.dumps(case['expected'], ensure_ascii=False)[:300]}`; Actual: `{json.dumps(case['actual'], ensure_ascii=False)[:300]}`")
        lines.append("")
    if not failed_any: lines.append("No failed evaluated cases.")
    regression = payload.get("regression", {})
    lines += ["", "## Regression", "", f"- Passed: {regression.get('passed', 'UNAVAILABLE')}", f"- Failed: {regression.get('failed', 'UNAVAILABLE')}", f"- Skipped: {regression.get('skipped', 'UNAVAILABLE')}", f"- Pass rate: {fmt(regression.get('pass_rate'))}", "", "## Methodology and limitations", "", "- Recommendation ground truth is generated from the frozen 18-product catalog snapshot and explicit category/price/brand rules, never from Agent output.", "- UserProfile and MarketingCopy are stochastic LLM evaluations with one run per case in this cost-bounded benchmark; repeat runs are recommended for confidence intervals.", "- UserProfile evidence metrics cover deterministically judgeable preferred-category fields. Null price ground truth is AMBIGUOUS and excluded, not counted as correct.", "- Marketing factual accuracy uses deterministic contradiction checks; it does not claim exhaustive semantic fact verification.", "- Stage 7/8 performance numbers are reused from their JSON artifacts and are not manually transcribed.", "", "## Resume Highlights", ""]
    highlights = []
    if sc.get("hard_constraint_accuracy") is not None: highlights.append(f"Built a versioned {payload['dataset']['total_cases']}-case Multi-Agent benchmark; measured recommendation hard-constraint accuracy at {fmt(sc['hard_constraint_accuracy'])} and NDCG@5 at {fmt(sc.get('ndcg_at_5'))}.")
    if sc.get("tool_selection_accuracy") is not None: highlights.append(f"Validated MCP tool selection at {fmt(sc['tool_selection_accuracy'])}, inventory value accuracy at {fmt(sc.get('inventory_value_accuracy'))}, and order transaction consistency at {fmt(sc.get('order_transaction_consistency'))}.")
    if sc.get("recommend_p95_ms") is not None: highlights.append(f"Measured Recommend P95 at {sc['recommend_p95_ms']} ms and 20-concurrency throughput at {sc.get('concurrency20_rps')} RPS with {fmt(sc.get('concurrency20_success_rate'))} business success.")
    if sc.get("regression_pass_rate") is not None: highlights.append(f"Maintained {fmt(sc['regression_pass_rate'])} regression pass rate for the measured production state.")
    lines.extend(f"- {item}" for item in highlights)
    return "\n".join(lines) + "\n"


async def run_benchmark(suite_name: str) -> dict[str, Any]:
    selected = []
    if suite_name == "all":
        selected = [cls for group in SUITES.values() for cls in group]
    elif suite_name in SUITES:
        selected = SUITES[suite_name]
    elif suite_name == "performance":
        selected = []
    else:
        raise ValueError(f"Unsupported suite: {suite_name}")
    suite_results = [await cls().evaluate() for cls in selected]
    dataset_suites = {}
    for path in sorted((ROOT / "evaluation" / "datasets").glob("*_benchmark.json")):
        # The separate RAG dataset is not part of the frozen 235-case suite.
        if path.name == "rag_retrieval_benchmark.json":
            continue
        meta = json.loads(path.read_text(encoding="utf-8"))["metadata"]
        dataset_suites[path.stem.removesuffix("_benchmark")] = {"case_count": meta["case_count"], "ground_truth_source": meta["ground_truth_source"]}
    payload: dict[str, Any] = {
        "benchmark_version": "final_benchmark_v1", "generated_at": datetime.now(timezone.utc).isoformat(), "requested_suite": suite_name,
        "environment": environment(), "dataset": {"version": DATASET_VERSION, "total_cases": sum(item["case_count"] for item in dataset_suites.values()), "suites": dataset_suites},
        "suites": [], "performance": performance_from_history(),
    }
    for suite in suite_results:
        value = asdict(suite)
        value["top_failed_cases"] = top_failures(suite.cases)
        payload["suites"].append(value)
    payload["regression"] = run_regression() if suite_name == "all" else {"status": "NOT_RUN_FOR_PARTIAL_SUITE"}
    payload["scorecard"] = scorecard(payload)
    payload["status"] = "PASS" if all(suite.status == "PASS" for suite in suite_results) and payload.get("regression", {}).get("failed", 0) == 0 else "FAIL"
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "final_benchmark_results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (REPORTS / "FINAL_BENCHMARK_REPORT.md").write_text(markdown(payload), encoding="utf-8")
    return payload
'''1. 遍历所有测试套件，转字典 + 追加重点失败用例信息，存入 payload
2. 判断是否全量测试，决定要不要跑回归测试
3. 生成 scorecard 汇总指标
4. 判定整体测试结果：全部套件 PASS + 回归无失败 → PASS，否则 FAIL
5. 创建目录，输出 `json原始结果` + `markdown可视化报告`
6. 返回报告数据'''
