"""Project-specific evaluation thresholds, not universal industry targets."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class EvaluationThresholds:
    recommendation_pass_rate: float = 0.90
    category_accuracy: float = 0.95
    price_constraint_rate: float = 1.0
    inventory_accuracy: float = 1.0
    transaction_consistency_rate: float = 1.0
    tool_selection_accuracy: float = 0.95
    tool_argument_accuracy: float = 0.95
    graph_routing_accuracy: float = 1.0
    robustness_pass_rate: float = 0.90
    recommendation_p95_ms: float = 15000.0
    graph_p95_ms: float = 18000.0
    order_p95_ms: float = 3000.0
    # Initial project acceptance thresholds. These are intentionally lenient
    # and are not presented as general industry standards.
    e2e_recommend_p95_ms: float = 30000.0
    e2e_graph_p95_ms: float = 35000.0
    e2e_success_rate: float = 0.90


@dataclass(frozen=True)
class EvaluationConfig:
    root: Path = field(default_factory=lambda: Path(__file__).resolve().parent)
    thresholds: EvaluationThresholds = field(default_factory=EvaluationThresholds)
    default_runs: int = 20
    default_warmup: int = 3
    e2e_base_url: str = field(
        default_factory=lambda: os.getenv("EVAL_E2E_BASE_URL", "http://127.0.0.1:8000")
    )
    e2e_timeout_seconds: float = field(
        default_factory=lambda: float(os.getenv("EVAL_E2E_TIMEOUT", "120"))
    )
    llm_judge_enabled: bool = field(
        default_factory=lambda: os.getenv("EVAL_LLM_JUDGE_ENABLED", "false").lower()
        in {"1", "true", "yes", "on"}
    )
    llm_judge_model: str | None = field(
        default_factory=lambda: os.getenv("EVAL_LLM_JUDGE_MODEL") or None
    )
    llm_judge_api_key: str | None = field(
        default_factory=lambda: os.getenv("EVAL_LLM_JUDGE_API_KEY") or None
    )
    llm_judge_base_url: str | None = field(
        default_factory=lambda: os.getenv("EVAL_LLM_JUDGE_BASE_URL") or None
    )
    baseline_filename: str = "baseline.json"

    @property
    def datasets_dir(self) -> Path:
        return self.root / "datasets"

    @property
    def reports_dir(self) -> Path:
        return self.root.parent / "evaluation_reports"

    @property
    def baseline_path(self) -> Path:
        return self.reports_dir / self.baseline_filename
