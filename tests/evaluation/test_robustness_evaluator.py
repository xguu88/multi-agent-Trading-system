import asyncio

from evaluation.evaluators.robustness_evaluator import RobustnessEvaluator


def test_robustness_failures_are_fake_and_recoverable():
    result = asyncio.run(RobustnessEvaluator().evaluate())
    assert result.status == "PASS"
    assert result.metrics["degradation_success_rate"] == 1.0
