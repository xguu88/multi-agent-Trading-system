from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def argument_metrics(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> dict[str, float]:
    exact = float(dict(expected) == dict(actual))
    field = sum(actual.get(key) == value for key, value in expected.items()) / len(expected) if expected else float(not actual)
    return {"argument_exact_match": exact, "argument_field_accuracy": field}


def consistency_rate(checks: Mapping[str, bool]) -> float:
    return sum(bool(value) for value in checks.values()) / len(checks) if checks else 1.0
