from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Any

from config import get_settings
from evaluation.config import EvaluationConfig
from evaluation.evaluators import (
    E2EPerformanceEvaluator, GenerationEvaluator, GraphEvaluator, InventoryEvaluator, OrderEvaluator,
    PerformanceEvaluator, RecommendationEvaluator, RobustnessEvaluator,
    ToolCallEvaluator,
)
from evaluation.models import EvaluationReport, SuiteResult
from evaluation.reporters.markdown_reporter import MarkdownReporter


class EvaluationRunner:
    EVALUATORS = {
        "recommendation": RecommendationEvaluator,
        "inventory": InventoryEvaluator,
        "order": OrderEvaluator,
        "tools": ToolCallEvaluator,
        "graph": GraphEvaluator,
        "robustness": RobustnessEvaluator,
        "generation": GenerationEvaluator,
        "performance": PerformanceEvaluator,
        "performance-e2e": E2EPerformanceEvaluator,
    }

    def __init__(self, config: EvaluationConfig | None = None) -> None:
        self.config = config or EvaluationConfig()

    async def run(
        self, suite: str = "all", runs: int | None = None,
        save_baseline: bool = False, compare_baseline: bool = False,
        llm_judge: bool = False, warmup: int | None = None,
        include_order_write: bool = False,
    ) -> tuple[EvaluationReport, Path]:
        if suite == "performance-isolated":
            suite = "performance"
        names = list(self.EVALUATORS) if suite == "all" else [suite]
        suites: list[SuiteResult] = []
        for name in names:
            evaluator = self.EVALUATORS[name](self.config)
            suites.append(await evaluator.evaluate(
                runs=runs or self.config.default_runs,
                warmup=self.config.default_warmup if warmup is None else warmup,
                include_order_write=include_order_write,
                llm_judge=llm_judge,
            ))
        overall = self._overall_metrics(suites)
        status = self._assessment(suites, overall)
        baseline_metrics = self._baseline_metrics(suites, overall)
        comparison = self._compare(baseline_metrics) if compare_baseline else {}
        settings = get_settings()
        real_e2e = any(item.name == "performance_e2e" for item in suites)
        report = EvaluationReport(
            suites=suites, status=status, overall_metrics=overall,
            environment={
                "Python": platform.python_version(), "Model": settings.llm_model,
                "MCP enabled": settings.mcp_enabled,
                "Redis": (
                    f"{settings.redis_host}:{settings.redis_port}/{settings.redis_db} "
                    f"({'included through HTTP path; direct status unavailable' if real_e2e else 'not contacted'})"
                ),
                "Database": (
                    "service-managed SQLite through HTTP plus isolated temporary SQLite"
                    if real_e2e else "isolated temporary SQLite; production DB not contacted"
                ),
            }, baseline_comparison=comparison,
        )
        path = MarkdownReporter().write(report, self.config.reports_dir)
        if save_baseline or (suite == "all" and not self.config.baseline_path.exists()):
            self._save_baseline(baseline_metrics)
        return report, path

    def _overall_metrics(self, suites: list[SuiteResult]) -> dict[str, Any]:
        by_name = {suite.name: suite for suite in suites}
        get = lambda suite, metric, default="N/A": by_name.get(suite, SuiteResult(suite)).metrics.get(metric, default)
        evaluated = [case for suite in suites for case in suite.cases if case.status != "SKIPPED"]
        return {
            "Task Completion Rate": sum(case.passed for case in evaluated) / len(evaluated) if evaluated else 1.0,
            "Recommendation Hard Constraint Accuracy": get("recommendation", "category_accuracy"),
            "Precision@K": get("recommendation", "precision_at_k"),
            "Tool Selection Accuracy": get("tools", "tool_selection_accuracy"),
            "Argument Accuracy": get("tools", "argument_accuracy"),
            "Inventory Accuracy": get("inventory", "inventory_accuracy"),
            "Redis/SQLite Consistency": get("inventory", "redis_sqlite_consistency_rate"),
            "Transaction Consistency": get("order", "transaction_consistency_rate"),
            "LangGraph Routing Accuracy": get("graph", "routing_accuracy"),
            "Failure Recovery Rate": get("robustness", "degradation_success_rate"),
        }

    def _assessment(self, suites: list[SuiteResult], overall: dict[str, Any]) -> str:
        critical = {
            "Redis/SQLite Consistency": self.config.thresholds.transaction_consistency_rate,
            "Transaction Consistency": self.config.thresholds.transaction_consistency_rate,
            "LangGraph Routing Accuracy": self.config.thresholds.graph_routing_accuracy,
        }
        for key, threshold in critical.items():
            value = overall.get(key)
            if isinstance(value, (int, float)) and value < threshold:
                return "FAIL"
        failures = sum(case.status == "FAIL" for suite in suites for case in suite.cases)
        return "PASS" if failures == 0 else "WARNING"

    def _save_baseline(self, metrics: dict[str, Any]) -> None:
        self.config.reports_dir.mkdir(parents=True, exist_ok=True)
        merged: dict[str, Any] = {}
        if self.config.baseline_path.exists():
            merged.update(json.loads(self.config.baseline_path.read_text(encoding="utf-8")))
        merged.update(metrics)
        self.config.baseline_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def _baseline_metrics(
        suites: list[SuiteResult], overall: dict[str, Any]
    ) -> dict[str, Any]:
        snapshot = dict(overall)
        for suite in suites:
            prefix = {
                "performance": "isolated",
                "performance_e2e": "e2e",
            }.get(suite.name, suite.name)
            for key, value in suite.metrics.items():
                if isinstance(value, (int, float)):
                    snapshot[f"{prefix}.{key}"] = value
        return snapshot

    def _compare(self, current: dict[str, Any]) -> dict[str, Any]:
        if not self.config.baseline_path.exists():
            return {"status": "NO_BASELINE", "path": str(self.config.baseline_path)}
        baseline = json.loads(self.config.baseline_path.read_text(encoding="utf-8"))
        result: dict[str, Any] = {"path": str(self.config.baseline_path)}
        for key, value in current.items():
            old = baseline.get(key)
            if isinstance(value, (int, float)) and isinstance(old, (int, float)):
                delta = value - old
                normalized = key.lower()
                lower_is_better = (
                    any(token in normalized for token in (
                        "latency", "_p50", "_p95", "_p99", "error_rate", "unnecessary"
                    ))
                    or (
                        normalized.startswith(("performance.", "isolated.", "e2e."))
                        and normalized.endswith("_ms")
                    )
                )
                improved = delta < 0 if lower_is_better else delta > 0
                change_percent = (abs(delta) / abs(old) * 100) if old else None
                result[key] = {"baseline": old, "current": value, "delta": delta,
                               "change_percent": change_percent,
                               "classification": "UNCHANGED" if delta == 0 else "IMPROVEMENT" if improved else "REGRESSION"}
        return result
