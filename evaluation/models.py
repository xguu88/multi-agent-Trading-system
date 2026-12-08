from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass
class CaseResult:
    case_id: str
    suite: str
    passed: bool
    metrics: dict[str, float] = field(default_factory=dict)
    expected: Any = None
    actual: Any = None
    failure_reason: str | None = None
    latency_ms: float = 0.0
    status: str = "PASS"

    def __post_init__(self) -> None:
        if self.status in {"SKIPPED", "ERROR"}:
            return
        self.status = "PASS" if self.passed else "FAIL"


@dataclass
class SuiteResult:
    name: str
    cases: list[CaseResult] = field(default_factory=list)
    metrics: dict[str, float | int | str | None] = field(default_factory=dict)
    duration_ms: float = 0.0
    status: str = "PASS"

    def finalize(self) -> "SuiteResult":
        evaluated = [case for case in self.cases if case.status != "SKIPPED"]
        passed = sum(case.passed for case in evaluated)
        self.metrics.setdefault("case_count", len(self.cases))
        self.metrics.setdefault("evaluated_count", len(evaluated))
        self.metrics.setdefault("passed_count", passed)
        self.metrics.setdefault(
            "pass_rate", passed / len(evaluated) if evaluated else 1.0
        )
        self.status = "PASS" if all(case.passed for case in evaluated) else "FAIL"
        if not evaluated:
            self.status = "SKIPPED"
        return self


@dataclass
class EvaluationReport:
    suites: list[SuiteResult]
    status: str
    overall_metrics: dict[str, Any]
    environment: dict[str, Any]
    baseline_comparison: dict[str, Any] = field(default_factory=dict)
    generated_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
