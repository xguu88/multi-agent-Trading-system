from evaluation.models import CaseResult, EvaluationReport, SuiteResult
from evaluation.reporters.markdown_reporter import MarkdownReporter


def test_reporter_contains_all_required_sections_and_failure_evidence():
    report = EvaluationReport(
        suites=[SuiteResult("recommendation", [CaseResult("bad-case", "recommendation", False, expected={"x": 1}, actual={"x": 2}, failure_reason="mismatch")]).finalize()],
        status="WARNING", overall_metrics={"Task Completion Rate": 0.0},
        environment={"Python": "test"},
    )
    text = MarkdownReporter().render(report)
    for number in range(1, 14):
        assert f"## {number}." in text
    assert "bad-case" in text
    assert "mismatch" in text
    assert "**WARNING**" in text
