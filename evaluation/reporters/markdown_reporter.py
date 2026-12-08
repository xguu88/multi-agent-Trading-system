from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from evaluation.models import EvaluationReport


class MarkdownReporter:
    SECTION_MAP = {
        "recommendation": "## 3. Recommendation Evaluation",
        "tools": "## 4. MCP Tool Evaluation",
        "inventory": "## 5. Inventory Evaluation",
        "order": "## 6. Order Evaluation",
        "graph": "## 7. LangGraph Evaluation",
        "robustness": "## 8. Robustness Evaluation",
        "generation": "## 9. Generation Quality",
        "performance": "## 10. Isolated Performance",
    }

    def render(self, report: EvaluationReport) -> str:
        lines = ["# E-Commerce Multi-Agent Evaluation Report", "", "## 1. Environment", ""]
        for key, value in report.environment.items():
            lines.append(f"- {key}: `{value}`")
        lines.extend(["", "## 2. Overall Scorecard", "", "| Metric | Value |", "|---|---:|"])
        for key, value in report.overall_metrics.items():
            lines.append(f"| {key} | {self._display(value)} |")

        suites = {suite.name: suite for suite in report.suites}
        for name, heading in self.SECTION_MAP.items():
            lines.extend(["", heading, ""])
            suite = suites.get(name)
            if suite is None:
                lines.append("未执行。")
                continue
            lines.append(f"状态：**{suite.status}**；耗时：{suite.duration_ms:.2f} ms")
            lines.extend(["", "| Metric | Value |", "|---|---:|"])
            for key, value in suite.metrics.items():
                lines.append(f"| {key} | {self._display(value)} |")

        e2e = suites.get("performance_e2e")
        lines.extend(["", "## Real E2E Performance", ""])
        if e2e is None:
            lines.append("未执行。")
        else:
            lines.extend(self._render_e2e(e2e))

        failed = [case for suite in report.suites for case in suite.cases if case.status == "FAIL"]
        lines.extend(["", "## 11. Failed Cases", ""])
        if not failed:
            lines.append("无。")
        for case in failed:
            lines.extend([
                f"### {case.case_id}", "",
                f"- input: `{self._json(case.actual)}`",
                f"- expected: `{self._json(case.expected)}`",
                f"- actual: `{self._json(case.actual)}`",
                f"- failure_reason: {case.failure_reason or '未满足阈值'}", "",
            ])
        lines.extend(["## 12. Baseline Comparison", ""])
        if report.baseline_comparison:
            for key, value in report.baseline_comparison.items():
                lines.append(f"- {key}: {self._display(value)}")
        else:
            lines.append("本次未请求基线对比。")
        lines.extend([
            "", "## 13. Final Assessment", "",
            f"**{report.status}**", "",
            "结论由 evaluation/config.py 中项目专用阈值和确定性用例结果计算，未由 LLM 主观决定。",
        ])
        return "\n".join(lines) + "\n"

    def _render_e2e(self, suite) -> list[str]:
        metrics = suite.metrics
        lines = [f"状态：**{suite.status}**；耗时：{suite.duration_ms:.2f} ms", ""]
        lines.extend([
            "### Environment", "",
            f"- FastAPI URL: `{metrics.get('fastapi_url', 'UNAVAILABLE')}`",
            f"- Health: `{metrics.get('health', 'UNAVAILABLE')}`",
            f"- MCP enabled: `{metrics.get('mcp_enabled', 'UNAVAILABLE')}`",
            f"- Redis status: `{metrics.get('redis_status', 'UNAVAILABLE')}`",
            f"- Database: `{metrics.get('database', 'UNAVAILABLE')}`",
            f"- Model: `{metrics.get('model', 'UNAVAILABLE')}`", "",
        ])
        for prefix, heading in (("recommend", "Recommend E2E"), ("graph", "Graph E2E")):
            lines.extend([
                f"### {heading}", "", "| Metric | Value |", "|---|---:|",
                f"| Count | {self._display(metrics.get(f'{prefix}_count', 'UNAVAILABLE'))} |",
                f"| Mean | {self._display(metrics.get(f'{prefix}_mean_ms', 'UNAVAILABLE'))} ms |",
                f"| P50 | {self._display(metrics.get(f'{prefix}_p50_ms', 'UNAVAILABLE'))} ms |",
                f"| P95 | {self._display(metrics.get(f'{prefix}_p95_ms', 'UNAVAILABLE'))} ms |",
                f"| P99 | {self._display(metrics.get(f'{prefix}_p99_ms', 'UNAVAILABLE'))} ms |",
                f"| Success Rate | {self._display(metrics.get(f'{prefix}_success_rate', 'UNAVAILABLE'))} |",
                f"| Sequential E2E RPS | {self._display(metrics.get(f'{prefix}_sequential_rps', 'UNAVAILABLE'))} |", "",
            ])
        lines.extend([
            "### Order E2E", "",
            f"- Executed: `{metrics.get('order_executed', False)}`",
            f"- Status: {metrics.get('order_status', 'SKIPPED')}",
            f"- P50: `{metrics.get('order_p50_ms', 'UNAVAILABLE')}`",
            f"- P95: `{metrics.get('order_p95_ms', 'UNAVAILABLE')}`",
            f"- P99: `{metrics.get('order_p99_ms', 'UNAVAILABLE')}`", "",
            "### Agent Latency Breakdown", "",
        ])
        breakdown = metrics.get("agent_latency_breakdown", {})
        if breakdown:
            lines.extend(["| Agent | Mean | P50 | P95 | P99 |", "|---|---:|---:|---:|---:|"])
            for name, values in breakdown.items():
                lines.append(
                    f"| {name} | {values.get('mean', 0):.2f} | {values.get('p50', 0):.2f} | "
                    f"{values.get('p95', 0):.2f} | {values.get('p99', 0):.2f} |"
                )
        else:
            lines.append("UNAVAILABLE")
        lines.extend([
            "", "Agent latency之和不等于E2E总耗时：Agent可能并行，且HTTP、序列化、调度和MCP开销不在单Agent耗时中。", "",
            "### Observability Gaps", "",
            f"- MCP latency: `{metrics.get('mcp_latency', 'UNAVAILABLE')}`",
            f"- LLM latency: `{metrics.get('llm_latency', 'UNAVAILABLE')}`",
            f"- Token Usage: `{metrics.get('token_usage', 'UNAVAILABLE')}`",
            f"- Fallback active: `{metrics.get('fallback_active', 'UNAVAILABLE')}`",
            f"- Agent failures: `{self._json(metrics.get('agent_failure_summary', {}))}`",
            f"- Graph agent status: `{metrics.get('graph_agent_status', 'UNAVAILABLE')}`", "",
            "### Observed Bottleneck", "",
            f"`{self._json(metrics.get('observed_bottleneck', 'UNAVAILABLE'))}`", "",
            "本节RPS为顺序采样的 Sequential E2E RPS，不代表并发压测吞吐量。",
        ])
        return lines

    def write(self, report: EvaluationReport, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"ecommerce_agent_eval_{datetime.now():%Y%m%d_%H%M%S}.md"
        path.write_text(self.render(report), encoding="utf-8")
        return path

    @staticmethod
    def _display(value) -> str:
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value)

    @staticmethod
    def _json(value) -> str:
        return json.dumps(value, ensure_ascii=False, default=str)
