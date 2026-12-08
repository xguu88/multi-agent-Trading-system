from __future__ import annotations

from evaluation.evaluators.base import BaseEvaluator
from evaluation.judges.llm_judge import LLMJudge
from evaluation.models import CaseResult, SuiteResult


class GenerationEvaluator(BaseEvaluator):
    suite_name = "generation"

    async def _evaluate(self, **kwargs) -> SuiteResult:
        judge = kwargs.get("judge") or LLMJudge(
            enabled=kwargs.get("llm_judge", self.config.llm_judge_enabled),
            config=self.config,
        )
        results = []
        score_values: dict[str, list[int]] = {}
        judge_model = None
        same_model = None
        for case in self.load_cases("generation_cases.json"):
            judged = await judge.evaluate(
                case["task"], case.get("sample_output"), case.get("evidence")
            )
            judge_model = judged.model or judge_model
            same_model = judged.same_as_production_model if judged.same_as_production_model is not None else same_model
            for key, value in judged.scores.items():
                score_values.setdefault(key, []).append(value)
            results.append(CaseResult(case["id"], self.suite_name, judged.status == "PASS",
                {key: float(value) for key, value in judged.scores.items()},
                case.get("criteria"), case.get("sample_output"), judged.reason,
                status=judged.status))
        judge_status = (
            "EXECUTED" if any(case.status == "PASS" for case in results)
            else "ERROR" if any(case.status == "ERROR" for case in results)
            else "SKIPPED"
        )
        metrics = {
            "judge": judge_status,
            "judge_model": judge_model or "UNAVAILABLE",
            "judge_model_same_as_production": "YES" if same_model else "NO" if same_model is False else "UNAVAILABLE",
            "token_usage": "UNAVAILABLE",
        }
        for key, values in score_values.items():
            metrics[f"{key}_mean"] = sum(values) / len(values)
        return SuiteResult(self.suite_name, results, metrics)
