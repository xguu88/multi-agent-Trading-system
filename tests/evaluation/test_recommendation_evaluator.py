import asyncio

from evaluation.evaluators.recommendation_evaluator import RecommendationEvaluator


def test_recommendation_dataset_has_twenty_passing_cases():
    result = asyncio.run(RecommendationEvaluator().evaluate())
    assert len(result.cases) >= 20
    assert result.status == "PASS"
    assert result.metrics["precision_at_k"] == 1.0
