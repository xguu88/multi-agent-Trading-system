from __future__ import annotations

import math

from evaluation.benchmark_runner import markdown
from evaluation.metrics.classification_metrics import precision_recall_f1
from evaluation.metrics.ranking_metrics import hit_rate_at_k, ndcg_at_k, precision_at_k, recall_at_k
from evaluation.metrics.reliability_metrics import argument_metrics, consistency_rate


def test_precision_recall_f1_counts_are_correct():
    result = precision_recall_f1({"A", "B", "C"}, ["A", "B", "X"])
    assert result == {"tp": 2, "fp": 1, "fn": 1, "precision": 2 / 3, "recall": 2 / 3, "f1": 2 / 3}


def test_precision_at_k_uses_fixed_k_denominator():
    assert precision_at_k(["A"], {"A"}, 3) == 1 / 3


def test_recall_and_hit_rate_at_k():
    assert recall_at_k(["A", "X", "B"], {"A", "B", "C"}, 3) == 2 / 3
    assert hit_rate_at_k(["X", "A"], {"A"}, 1) == 0
    assert hit_rate_at_k(["X", "A"], {"A"}, 2) == 1


def test_ndcg_supports_graded_relevance():
    relevance = {"A": 3, "B": 2, "C": 1}
    assert ndcg_at_k(["A", "B", "C"], relevance, 3) == 1
    expected_dcg = (2**1 - 1) / math.log2(2) + (2**3 - 1) / math.log2(3) + (2**2 - 1) / math.log2(4)
    ideal_dcg = (2**3 - 1) / math.log2(2) + (2**2 - 1) / math.log2(3) + (2**1 - 1) / math.log2(4)
    assert ndcg_at_k(["C", "A", "B"], relevance, 3) == expected_dcg / ideal_dcg


def test_tool_argument_exact_and_field_accuracy():
    result = argument_metrics({"product_id": "P001", "quantity": 2}, {"product_id": "P001", "quantity": 1})
    assert result == {"argument_exact_match": 0.0, "argument_field_accuracy": 0.5}


def test_transaction_consistency_metric():
    assert consistency_rate({"status": True, "stock": True, "redis": True}) == 1
    assert consistency_rate({"status": True, "stock": False}) == 0.5


def test_final_report_generation_contains_scorecard_and_resume_highlights():
    payload = {
        "generated_at": "2026-09-01T00:00:00Z", "dataset": {"total_cases": 235, "suites": {}},
        "scorecard": {"hard_constraint_accuracy": 1.0, "ndcg_at_5": 0.8, "regression_pass_rate": 1.0},
        "performance": {"e2e": {}, "concurrency": []}, "suites": [], "regression": {"passed": 1, "failed": 0, "skipped": 0, "pass_rate": 1.0},
    }
    report = markdown(payload)
    assert "Final Scorecard" in report
    assert "Resume Highlights" in report
    assert "235" in report
