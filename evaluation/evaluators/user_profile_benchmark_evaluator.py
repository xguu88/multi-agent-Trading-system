from __future__ import annotations

import time

from agents.user_profile_agent import UserProfileAgent
from evaluation.benchmark_utils import load_benchmark, mean
from evaluation.evaluators.base import BaseEvaluator
from evaluation.metrics.agent_quality_metrics import profile_quality
from evaluation.models import CaseResult, SuiteResult


class UserProfileBenchmarkEvaluator(BaseEvaluator):
    suite_name = "user_profile"

    async def _evaluate(self, **kwargs) -> SuiteResult:
        metadata, cases = load_benchmark("user_profile_benchmark.json", self.config)
        results = []
        agent = UserProfileAgent()
        for case in cases:
            started = time.perf_counter()
            output = await agent.run(user_id=case["user_id"], context=case["context"])
            latency = (time.perf_counter() - started) * 1000
            if output.profile is None:
                metrics = {"schema_accuracy": 0.0, "field_accuracy": 0.0, "evidence_support_rate": 0.0, "unsupported_inference_rate": 1.0}
                actual = None
            else:
                metrics = profile_quality(output.profile, case["expected"], case["evidence_terms"])
                actual = output.profile.model_dump(mode="json")
            passed = output.success and metrics["schema_accuracy"] == 1.0 and metrics["field_accuracy"] == 1.0 and metrics["unsupported_inference_rate"] == 0.0
            results.append(CaseResult(case["id"], self.suite_name, passed, metrics, case["expected"], actual,
                None if passed else "画像字段与可观察证据不一致或存在无证据推断", latency))
        suite = SuiteResult(self.suite_name, results)
        for key in results[0].metrics: suite.metrics[key] = mean([r.metrics[key] for r in results])
        suite.metrics.update({"dataset_version": metadata["version"], "run_count": len(results)})
        return suite
