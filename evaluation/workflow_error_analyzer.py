"""Read-only analysis of existing evaluation evidence; never execute or repair.

Queries are always redacted, including synthetic cases: arbitrary user text is
not safely anonymizable with regex. Internal data, prompts and exception text
are never retained. Additional typed evidence is optional, not a new execution.
"""
from __future__ import annotations

from collections import Counter
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from evaluation.workflow_evaluator import CaseEvaluation, EvaluationReport, ExpectedIntent, WorkflowCase, WorkflowEvaluator
from models.planner_schema import ExecutionPlan
from models.schemas import AgentResult
from models.workflow_response import WorkflowResponse
from services.query_workflow_service import WorkflowError

Category = Literal['intent_error', 'planner_error', 'workflow_error', 'agent_error', 'validation_error']
Stage = Literal['QUERY', 'PLANNER', 'WORKFLOW', 'AGENT', 'VALIDATION']
STATUSES = Literal['success', 'failure', 'clarification', 'UNAVAILABLE']
CODES = {'QUERY_ERROR', 'PLANNER_ERROR', 'WORKFLOW_ERROR', 'AGENT_ERROR',
         'EVALUATION_INVALID_RUNTIME_EVIDENCE', 'QUERY_EMPTY', 'QUERY_TOO_LONG',
         'QUERY_PARSE_FAILED', 'QUERY_NEEDS_CLARIFICATION', 'PLAN_INVALID_INTENT',
         'PLAN_NEEDS_CLARIFICATION', 'PLAN_GENERATION_FAILED', 'PRODUCT_AGENT_FAILED',
         'INVENTORY_AGENT_FAILED', 'MARKETING_AGENT_FAILED', 'WORKFLOW_QUERY_FAILED',
         'WORKFLOW_PLAN_FAILED', 'WORKFLOW_GRAPH_FAILED', 'WORKFLOW_CONTEXT_FAILED',
         'WORKFLOW_LIFECYCLE_FAILED', 'WORKFLOW_REQUEST_INVALID', 'WORKFLOW_NEEDS_CLARIFICATION'}
ROLES = {'user_query', 'planner', 'product_rec', 'inventory', 'marketing_copy'}
ASSERTION_FIELDS = {'status', 'error_code', 'runtime_evidence',
                    *('intent.' + key for key in ExpectedIntent.model_fields)}


class ErrorAnalysisInputError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


class OutcomeSummary(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    status: STATUSES
    error_code: str | None = None
    passed: bool | None = None
    intent_correct: bool | None = None
    agent_name: str | None = None
    plan_steps: list[str] | None = None
    response_product_count: int | None = Field(default=None, ge=0)


class WorkflowCaseError(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    case_id: str
    query: Literal['[REDACTED]'] = '[REDACTED]'
    expected: OutcomeSummary
    actual: OutcomeSummary
    failed_stage: Stage
    category: Category
    error_code: str
    reason: Literal['INVALID_RUNTIME_EVIDENCE', 'INTENT_ASSERTION_MISMATCH',
                    'REPORTED_STAGE_FAILURE', 'OUTCOME_ASSERTION_MISMATCH', 'UNSPECIFIED_FAILURE']
    expected_outcome_matched: bool
    mismatched_fields: list[str] = Field(default_factory=list, max_length=20)


class WorkflowErrorReport(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    total_cases: int = Field(ge=0)
    success_cases: int = Field(ge=0)
    failed_cases: int = Field(ge=0)
    clarification_cases: int = Field(ge=0)
    assertion_failed_cases: int = Field(ge=0)
    analyzed_cases: int = Field(ge=0)
    unexpected_cases: int = Field(ge=0)
    intent_error: int = Field(ge=0)
    planner_error: int = Field(ge=0)
    workflow_error: int = Field(ge=0)
    agent_error: int = Field(ge=0)
    validation_error: int = Field(ge=0)
    status: Literal['EMPTY', 'ANALYZED']
    cases: list[WorkflowCaseError]
    query_policy: Literal['always_redacted'] = 'always_redacted'
    root_cause_scope: Literal['reported_evidence_only'] = 'reported_evidence_only'


def _safe_code(code):
    return code if isinstance(code, str) and code in CODES else None


def _code_category(code):
    if code == 'EVALUATION_INVALID_RUNTIME_EVIDENCE': return 'validation_error'
    if code in {'AGENT_ERROR', 'PRODUCT_AGENT_FAILED', 'INVENTORY_AGENT_FAILED', 'MARKETING_AGENT_FAILED'}:
        return 'agent_error'
    if code and (code.startswith('PLAN') or code == 'WORKFLOW_PLAN_FAILED'): return 'planner_error'
    if code and (code.startswith('QUERY') or code in {'WORKFLOW_QUERY_FAILED', 'WORKFLOW_REQUEST_INVALID',
                                                     'WORKFLOW_NEEDS_CLARIFICATION'}): return 'intent_error'
    if code and code.startswith('WORKFLOW'): return 'workflow_error'
    return None


class WorkflowErrorAnalyzer:
    def analyze(self, results: EvaluationReport | list[CaseEvaluation], *,
                dataset: list[WorkflowCase] | None = None, evidence: dict | None = None) -> WorkflowErrorReport:
        """evidence maps case ID to an existing typed error/result/plan/response.

        Dataset supplies expected status/code ONLY. No query, intent terms or
        user facts are copied. Invalid input is rejected, never empty success.
        """
        report = None
        try:
            if isinstance(results, EvaluationReport):
                report = EvaluationReport.model_validate(results.model_dump())
                results = report.results
            if not isinstance(results, list) or len(results) > 5000:
                raise ErrorAnalysisInputError('ANALYSIS_TYPED_RESULTS_REQUIRED')
            if any(not isinstance(row, CaseEvaluation) for row in results):
                raise ErrorAnalysisInputError('ANALYSIS_TYPED_RESULTS_REQUIRED')
            rows = [CaseEvaluation.model_validate(row.model_dump()) for row in results]
        except ValidationError as exc:
            raise ErrorAnalysisInputError('ANALYSIS_INVALID_RESULT_SCHEMA') from exc
        ids = [row.case_id for row in rows]
        if len(ids) != len(set(ids)) or any(not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', cid) for cid in ids):
            raise ErrorAnalysisInputError('ANALYSIS_INVALID_OR_DUPLICATE_CASE_ID')
        if any(row.passed and (row.mismatched_fields or row.intent_correct is False) for row in rows):
            raise ErrorAnalysisInputError('ANALYSIS_INCONSISTENT_CASE_ASSERTIONS')
        counts = Counter(row.status for row in rows)
        if report is not None and (report.total_cases != len(rows) or report.success_count != counts['success']
                or report.failure_count != counts['failure'] or report.clarification_count != counts['clarification']
                or report.passed_cases != sum(row.passed for row in rows)):
            raise ErrorAnalysisInputError('ANALYSIS_INCONSISTENT_REPORT_COUNTS')
        definitions = {case.case_id: case for case in WorkflowEvaluator._cases(dataset)} if dataset is not None else {}
        if dataset is not None and not set(ids) <= set(definitions):
            raise ErrorAnalysisInputError('ANALYSIS_CASE_NOT_IN_DATASET')
        evidence = {} if evidence is None else evidence
        if not isinstance(evidence, dict) or not set(evidence) <= set(ids):
            raise ErrorAnalysisInputError('ANALYSIS_INVALID_EVIDENCE_KEYS')
        if any(not isinstance(v, (WorkflowError, AgentResult, ExecutionPlan, WorkflowResponse))
               for v in evidence.values()):
            raise ErrorAnalysisInputError('ANALYSIS_TYPED_EVIDENCE_REQUIRED')
        details = []
        for row in rows:
            item = evidence.get(row.case_id)
            # Validate additional schemas before projection, even successful cases.
            try:
                if isinstance(item, WorkflowResponse): item = WorkflowResponse.model_validate(item.model_dump())
                elif isinstance(item, ExecutionPlan): item = type(item).model_validate_json(item.model_dump_json())
                elif isinstance(item, AgentResult): item = AgentResult.model_validate(item.model_dump())
            except ValidationError as exc:
                raise ErrorAnalysisInputError('ANALYSIS_INVALID_TYPED_EVIDENCE') from exc
            if row.status != 'failure' and row.passed:
                continue  # Expected clarification is not an error.
            code = _safe_code(row.error_code)
            category = _code_category(code)
            if isinstance(item, WorkflowError):
                category = _code_category(_safe_code(item.cause_code)) or _code_category(_safe_code(item.code))
                if category is None:
                    category = {'QUERY':'intent_error', 'PLAN':'planner_error', 'GRAPH':'workflow_error',
                                'CONTEXT':'workflow_error','LIFECYCLE':'workflow_error'}.get(item.stage)
                code = _safe_code(item.cause_code) or _safe_code(item.code) or code
            elif isinstance(item, AgentResult) and not item.success:
                category = {'user_query':'intent_error','planner':'planner_error'}.get(item.agent_name, 'agent_error')
                code = _safe_code(item.error_code) or code
            invalid = 'runtime_evidence' in row.mismatched_fields or row.error_code == 'EVALUATION_INVALID_RUNTIME_EVIDENCE'
            intent_bad = row.intent_correct is False or any(k.startswith('intent.') for k in row.mismatched_fields)
            if invalid:
                category, reason = 'validation_error', 'INVALID_RUNTIME_EVIDENCE'
            elif category is not None:
                reason = 'REPORTED_STAGE_FAILURE'
            elif intent_bad:
                category, reason = 'intent_error', 'INTENT_ASSERTION_MISMATCH'
            else:
                category = 'workflow_error'
                reason = 'OUTCOME_ASSERTION_MISMATCH' if not row.passed else 'UNSPECIFIED_FAILURE'
            definition = definitions.get(row.case_id)
            expected = OutcomeSummary(status=definition.expected_status if definition else 'UNAVAILABLE',
                error_code=_safe_code(definition.expected_error_code) if definition else None)
            actual = OutcomeSummary(status=row.status, error_code=code, passed=row.passed,
                intent_correct=row.intent_correct,
                agent_name=item.agent_name if isinstance(item, AgentResult) and item.agent_name in ROLES else None,
                plan_steps=[s.step_name.value for s in item.steps] if isinstance(item, ExecutionPlan) else None,
                response_product_count=len(item.products) if isinstance(item, WorkflowResponse) else None)
            details.append(WorkflowCaseError(case_id=row.case_id, expected=expected, actual=actual,
                category=category, failed_stage={'intent_error':'QUERY', 'planner_error':'PLANNER',
                    'workflow_error':'WORKFLOW','agent_error':'AGENT','validation_error':'VALIDATION'}[category],
                error_code=code or 'UNAVAILABLE', reason=reason, expected_outcome_matched=row.passed,
                mismatched_fields=list(dict.fromkeys(k for k in row.mismatched_fields if k in ASSERTION_FIELDS))))
        categories = Counter(detail.category for detail in details)
        return WorkflowErrorReport(total_cases=len(rows), success_cases=counts['success'], failed_cases=counts['failure'],
            clarification_cases=counts['clarification'], assertion_failed_cases=sum(not r.passed for r in rows),
            analyzed_cases=len(details), unexpected_cases=sum(not d.expected_outcome_matched for d in details),
            **{name:categories[name] for name in ('intent_error','planner_error','workflow_error','agent_error','validation_error')},
            status='ANALYZED' if rows else 'EMPTY', cases=details)
