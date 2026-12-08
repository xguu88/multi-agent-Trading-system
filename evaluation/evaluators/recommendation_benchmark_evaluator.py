from __future__ import annotations

import time

from agents.product_rec_agent import ProductRecAgent
from evaluation.benchmark_utils import load_benchmark, mean
from evaluation.evaluators.base import BaseEvaluator
from evaluation.metrics.classification_metrics import precision_recall_f1
from evaluation.metrics.ranking_metrics import ranking_metrics
from evaluation.models import CaseResult, SuiteResult


class _SnapshotSource:
    product_repository = None

    async def search_products(self):
        return []


def constraints_pass(product, constraints: dict) -> bool:
    return bool(
        (not constraints.get("category") or product.category == constraints["category"])
        and (constraints.get("min_price") is None or product.price >= constraints["min_price"])
        and (constraints.get("max_price") is None or product.price <= constraints["max_price"])
        and (not constraints.get("brand") or product.brand.lower() == constraints["brand"].lower())
    )


class RecommendationBenchmarkEvaluator(BaseEvaluator):
    suite_name = "recommendation"

    async def _evaluate(self, **kwargs) -> SuiteResult:
        metadata, cases = load_benchmark("recommendation_benchmark.json", self.config)
        results = []
        for case in cases:
            agent = ProductRecAgent()
            agent.product_query_service = _SnapshotSource()  # type: ignore[assignment]
            started = time.perf_counter()
            output = await agent.run(query=case["query"], num_items=case["top_k"])
            latency = (time.perf_counter() - started) * 1000
            ids = [product.product_id for product in output.products]
            no_match_actual = not ids and bool(output.data.get("no_matching_products"))
            hard = float(all(constraints_pass(product, case["hard_constraints"]) for product in output.products))
            no_match = float(no_match_actual == case["expected_no_match"])
            if case["expected_no_match"]:
                metrics = {f"{name}_at_{k}": 1.0 for k in (1, 3, 5) for name in ("precision", "recall", "hit_rate", "ndcg")}
                classification = precision_recall_f1([], ids)
            else:
                metrics = ranking_metrics(ids, case["relevance"])
                classification = precision_recall_f1(case["relevant_product_ids"], ids)
            metrics.update({"hard_constraint_accuracy": hard, "no_match_accuracy": no_match,
                            "precision": float(classification["precision"]), "recall": float(classification["recall"]), "f1": float(classification["f1"])})
            passed = output.success and hard == 1.0 and no_match == 1.0
            results.append(CaseResult(case["id"], self.suite_name, passed, metrics,
                {"relevant": case["relevant_product_ids"], "constraints": case["hard_constraints"], "no_match": case["expected_no_match"]},
                {"product_ids": ids, "no_matching_products": output.data.get("no_matching_products")},
                None if passed else "硬约束或无匹配检测不符合基准真值", latency))
        suite = SuiteResult(self.suite_name, results)
        ranking_ids = {case["id"] for case in cases if not case["expected_no_match"]}
        no_match_ids = {case["id"] for case in cases if case["expected_no_match"]}
        for key in results[0].metrics:
            population = results
            if key.startswith(("precision_at_", "recall_at_", "hit_rate_at_", "ndcg_at_")):
                population = [item for item in results if item.case_id in ranking_ids]
            elif key == "no_match_accuracy":
                population = [item for item in results if item.case_id in no_match_ids]
            suite.metrics[key] = mean([item.metrics[key] for item in population])
        suite.metrics.update({"dataset_version": metadata["version"], "ranking_case_count": sum(not c["expected_no_match"] for c in cases), "no_match_case_count": sum(c["expected_no_match"] for c in cases)})
        return suite
