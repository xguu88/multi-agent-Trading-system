from evaluation.metrics.performance_metrics import e2e_request_summary, latency_summary, percentile


def test_percentile_and_summary_are_deterministic():
    values = [1, 2, 3, 4, 5]
    assert percentile(values, 50) == 3
    summary = latency_summary(values)
    assert summary["min"] == 1
    assert summary["max"] == 5
    assert summary["p95"] == 4.8
    assert summary["p99"] == 4.96


def test_e2e_latency_includes_business_failure_samples():
    summary = e2e_request_summary([
        {"success": False, "latency_ms": 100},
        {"success": False, "latency_ms": 300},
    ])

    assert summary["success_rate"] == 0
    assert summary["mean_ms"] == 200
    assert summary["p95_ms"] == 290
    assert summary["requests_per_second"] == 0
    assert summary["sequential_rps"] == 0
