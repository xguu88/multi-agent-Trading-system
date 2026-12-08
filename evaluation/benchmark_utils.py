from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evaluation.config import EvaluationConfig


DATASET_VERSION = "benchmark_v1"


def load_benchmark(filename: str, config: EvaluationConfig | None = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    path = (config or EvaluationConfig()).datasets_dir / filename
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("cases"), list):
        raise ValueError(f"Invalid versioned benchmark dataset: {path}")
    metadata = payload.get("metadata", {})
    if metadata.get("version") != DATASET_VERSION:
        raise ValueError(f"Unsupported dataset version in {path}: {metadata.get('version')}")
    return metadata, payload["cases"]


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def top_failures(cases: list[Any], limit: int = 5) -> list[dict[str, Any]]:
    return [
        {
            "case_id": case.case_id,
            "expected": case.expected,
            "actual": case.actual,
            "failure_reason": case.failure_reason,
        }
        for case in cases if not case.passed
    ][:limit]
