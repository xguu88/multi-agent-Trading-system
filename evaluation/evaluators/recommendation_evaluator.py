from __future__ import annotations

import time

from agents.product_rec_agent import ProductRecAgent
from evaluation.evaluators.base import BaseEvaluator
from evaluation.metrics.recommendation_metrics import (
    constraint_metrics,
    ranking_is_non_increasing,
)
from evaluation.models import CaseResult, SuiteResult


class _EmptyProductSource:
    product_repository = None

    async def search_products(self):
        return []


class RecommendationEvaluator(BaseEvaluator):
    suite_name = "recommendation"

    async def _evaluate(self, **kwargs) -> SuiteResult:
        results = []
        for case in self.load_cases("recommendation_cases.json"):
            agent = ProductRecAgent()
            agent.product_query_service = _EmptyProductSource()  # type: ignore[assignment]
            started = time.perf_counter()
            output = await agent.run(
                query=case["query"], num_items=case["expected"]["top_k"]
            )
            latency = (time.perf_counter() - started) * 1000
            metrics = constraint_metrics(output.products, case["expected"])
            metrics["ranking_accuracy"] = ranking_is_non_increasing(output.products)
            expected = case["expected"]
            required = ["category_accuracy", "price_constraint_rate", "tag_match_rate", "positive_score_rate", "precision_at_k", "ranking_accuracy"]
            passed = output.success and all(metrics[name] == 1.0 for name in required)
            results.append(CaseResult(
                case_id=case["id"], suite=self.suite_name, passed=passed,
                metrics=metrics, expected=expected,
                actual=[product.model_dump(mode="json") for product in output.products],
                failure_reason=None if passed else "推荐结果未满足确定性约束",
                latency_ms=latency,
            ))
        suite = SuiteResult(self.suite_name, results)
        if results:
            for metric in ("category_accuracy", "price_constraint_rate", "tag_match_rate", "positive_score_rate", "precision_at_k", "ranking_accuracy"):
                suite.metrics[metric] = sum(r.metrics[metric] for r in results) / len(results)
        return suite
