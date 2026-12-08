from __future__ import annotations

import math
import statistics
from typing import Any


def percentile(values: list[float], percentile_value: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * percentile_value / 100
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (rank - lower)


def latency_summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {key: 0.0 for key in ("mean", "min", "max", "p50", "p95", "p99", "std")}
    return {
        "mean": statistics.fmean(values),
        "min": min(values),
        "max": max(values),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "std": statistics.pstdev(values),
    }


def e2e_request_summary(records: list[dict[str, Any]]) -> dict[str, float | int]:
    """Summarize sequential HTTP samples without presenting them as load-test RPS."""
    successful = [record for record in records if record.get("success")]
    # Include degraded/error attempts: excluding them can hide the slowest path
    # and even report zero latency when every HTTP response falls back.
    values = [
        float(record["latency_ms"])
        for record in records
        if isinstance(record.get("latency_ms"), (int, float))
    ]
    latency = latency_summary(values)
    elapsed_seconds = sum(float(record["latency_ms"]) for record in records) / 1000
    count = len(records)
    success_count = len(successful)
    return {
        "count": count,
        "success_count": success_count,
        "error_count": count - success_count,
        "success_rate": success_count / count if count else 0.0,
        "mean_ms": latency["mean"],
        "min_ms": latency["min"],
        "max_ms": latency["max"],
        "std_ms": latency["std"],
        "p50_ms": latency["p50"],
        "p95_ms": latency["p95"],
        "p99_ms": latency["p99"],
        "requests_per_second": success_count / elapsed_seconds if elapsed_seconds else 0.0,
        "sequential_rps": success_count / elapsed_seconds if elapsed_seconds else 0.0,
    }
