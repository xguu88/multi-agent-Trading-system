from __future__ import annotations

from collections.abc import Iterable
from typing import Hashable


def confusion_counts(expected: Iterable[Hashable], actual: Iterable[Hashable]) -> dict[str, int]:
    expected_set, actual_set = set(expected), set(actual)
    return {
        "tp": len(expected_set & actual_set),
        "fp": len(actual_set - expected_set),
        "fn": len(expected_set - actual_set),
    }


def precision_recall_f1(expected: Iterable[Hashable], actual: Iterable[Hashable]) -> dict[str, float | int]:
    counts = confusion_counts(expected, actual)
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / (tp + fp) if tp + fp else float(not fn)
    recall = tp / (tp + fn) if tp + fn else float(not fp)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {**counts, "precision": precision, "recall": recall, "f1": f1}
