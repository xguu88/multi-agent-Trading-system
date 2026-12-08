from __future__ import annotations

from evaluation.benchmark_utils import load_benchmark, mean
from evaluation.evaluators.base import BaseEvaluator
from evaluation.evaluators.tool_call_evaluator import ToolCallEvaluator, _RecordingMCP, select_tool
from evaluation.metrics.reliability_metrics import argument_metrics
from evaluation.models import CaseResult, SuiteResult


class ToolCallBenchmarkEvaluator(BaseEvaluator):
    suite_name = "tool_call"

    async def _evaluate(self, **kwargs) -> SuiteResult:
        metadata, cases = load_benchmark("tool_call_benchmark.json", self.config)
        results = []
        for case in cases:
            intended_tool, intended_arguments = select_tool(case["query"])
            expected_arguments = dict(case["expected_arguments"])
            if intended_tool == "place_order":
                intended_arguments = {**intended_arguments, "idempotency_key": f"benchmark-{case['id']}"}
                expected_arguments["idempotency_key"] = f"benchmark-{case['id']}"
            client = _RecordingMCP()
            execution = await ToolCallEvaluator._execute_production_path(intended_tool, intended_arguments, client)
            actual_tool, actual_arguments = client.calls[-1] if client.calls else (None, {})
            args = argument_metrics(expected_arguments, actual_arguments)
            metrics = {"tool_selection_accuracy": float(actual_tool == case["expected_tool"]), **args, "tool_execution_success_rate": float(execution)}
            passed = all(value == 1.0 for value in metrics.values())
            results.append(CaseResult(case["id"], self.suite_name, passed, metrics,
                {"tool": case["expected_tool"], "arguments": expected_arguments}, {"tool": actual_tool, "arguments": actual_arguments},
                None if passed else "工具选择、参数或生产服务适配器执行失败"))
        suite = SuiteResult(self.suite_name, results)
        for key in results[0].metrics: suite.metrics[key] = mean([r.metrics[key] for r in results])
        suite.metrics["dataset_version"] = metadata["version"]
        return suite
