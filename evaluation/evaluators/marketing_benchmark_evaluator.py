from __future__ import annotations

import time

from agents.marketing_copy_agent import MarketingCopyAgent
from agents.product_rec_agent import MOCK_PRODUCTS, SEMANTIC_CANDIDATES
from evaluation.benchmark_utils import load_benchmark, mean
from evaluation.evaluators.base import BaseEvaluator
from evaluation.metrics.agent_quality_metrics import marketing_factual_quality
from evaluation.models import CaseResult, SuiteResult
from models.schemas import UserProfile, UserSegment


class MarketingBenchmarkEvaluator(BaseEvaluator):
    suite_name = "marketing"

    async def _evaluate(self, **kwargs) -> SuiteResult:
        metadata, cases = load_benchmark("marketing_benchmark.json", self.config)
        catalog = {p.product_id: p for p in [*MOCK_PRODUCTS, *SEMANTIC_CANDIDATES]}
        agent = MarketingCopyAgent()
        results = []
        for case in cases:
            products = [catalog[product_id].model_copy(deep=True) for product_id in case["product_ids"]]
            profile = UserProfile(user_id="marketing-benchmark", segments=[UserSegment(case["segment"])])
            started = time.perf_counter()
            output = await agent.run(user_profile=profile, products=products)
            latency = (time.perf_counter() - started) * 1000
            metrics = marketing_factual_quality(output.copies, products)
            passed = output.success and metrics["schema_accuracy"] == 1.0 and metrics["completion_rate"] == 1.0 and metrics["factual_accuracy"] == 1.0
            results.append(CaseResult(case["id"], self.suite_name, passed, metrics,
                {"product_ids": case["product_ids"]}, output.copies,
                None if passed else "文案缺失、商品映射错误或检测到与输入冲突的事实", latency))
        suite = SuiteResult(self.suite_name, results)
        for key in results[0].metrics: suite.metrics[key] = mean([r.metrics[key] for r in results])
        suite.metrics.update({"dataset_version": metadata["version"], "run_count": len(results), "llm_judge": "DISABLED; deterministic checks are authoritative"})
        return suite
