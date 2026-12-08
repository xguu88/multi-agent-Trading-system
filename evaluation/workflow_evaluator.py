"""Offline evaluation of Stage 6.1 only; no parser/business logic or storage.

Outcome counts describe execution, not correctness: expected invalid inputs are
failures but can pass their assertions. Intent accuracy is case-level exact
agreement on declared expected fields, not a general NLP quality estimate.
"""
from __future__ import annotations

import json
from math import floor, ceil, isfinite
from pathlib import Path
from time import perf_counter
from typing import Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from models.query_intent_schema import ClarificationResult, ValidatedUserIntent, ClarificationReason
from models.workflow_response import WorkflowResponse


class ExpectedIntent(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    categories: list[str] | None = None
    brands: list[str] | None = None
    excluded_brands: list[str] | None = None
    price_min: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    price_max: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    positive_features: list[str] | None = None
    negative_features: list[str] | None = None
    occasion: str | None = None
    needs_clarification: bool | None = None
    reason: ClarificationReason | None = None

    @model_validator(mode='after')
    def assertions_required(self):
        if not self.model_fields_set:
            raise ValueError('EVALUATION_EMPTY_INTENT_EXPECTATION')
        return self


class WorkflowCase(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    case_id: str = Field(min_length=1, max_length=64)
    category: Literal['simple', 'budget', 'brand_exclusion', 'multi_category', 'clarification', 'invalid']
    message: str = Field(max_length=10000)  # Includes deliberate invalid HTTP-size inputs.
    top_k: int = Field(default=3, ge=1, le=20)
    expected_status: Literal['success', 'clarification', 'failure']
    expected_intent: ExpectedIntent | None = None
    expected_error_code: Literal['QUERY_ERROR', 'PLANNER_ERROR', 'WORKFLOW_ERROR', 'AGENT_ERROR'] | None = None


class CaseEvaluation(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    case_id: str
    status: Literal['success', 'clarification', 'failure']
    passed: bool
    intent_correct: bool | None
    mismatched_fields: list[str] = Field(default_factory=list)
    latency_ms: float = Field(ge=0, allow_inf_nan=False)
    error_code: str | None = None


class EvaluationReport(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    total_cases: int = Field(ge=0)
    success_count: int = Field(ge=0)
    failure_count: int = Field(ge=0)
    clarification_count: int = Field(ge=0)
    passed_cases: int = Field(ge=0)
    failed_assertions: int = Field(ge=0)
    intent_evaluated_cases: int = Field(ge=0)
    intent_accuracy: float | None = Field(ge=0, le=1, allow_inf_nan=False)
    workflow_success_rate: float | None = Field(ge=0, le=1, allow_inf_nan=False)
    case_pass_rate: float | None = Field(ge=0, le=1, allow_inf_nan=False)
    latency_mean: float | None = Field(ge=0, allow_inf_nan=False)
    latency_p95: float | None = Field(ge=0, allow_inf_nan=False)
    latency_unit: Literal['ms'] = 'ms'
    latency_scope: Literal['offline_stage61_runtime_all_cases'] = 'offline_stage61_runtime_all_cases'
    status: Literal['EMPTY', 'COMPLETE']
    business_evidence: Literal['synthetic_offline_only'] = 'synthetic_offline_only'
    results: list[CaseEvaluation]


class EvaluationDatasetError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


class RuntimeEvidenceError(ValueError):
    def __init__(self):
        super().__init__('EVALUATION_INVALID_RUNTIME_EVIDENCE')


async def _offline_runtime(message: str, *, top_k: int):
    # Fresh request-local demo ports. No Agent construction or Parser copy here.
    from scripts.run_workflow_demo import run_demo, offline_dependencies
    return await run_demo(message, top_k=top_k, **offline_dependencies())


class WorkflowEvaluator:
    def __init__(self, *, runtime=None, clock: Callable[[], float] = perf_counter):
        self.runtime = _offline_runtime if runtime is None else runtime
        self.clock = clock

    @staticmethod
    def _cases(values):
        if not isinstance(values, list) or len(values) > 5000:
            raise EvaluationDatasetError('EVALUATION_DATASET_MUST_BE_BOUNDED_LIST')
        try:
            cases = [WorkflowCase.model_validate(v.model_dump(exclude_unset=True)
                     if isinstance(v, WorkflowCase) else v) for v in values]
        except ValidationError as exc:
            raise EvaluationDatasetError('EVALUATION_INVALID_CASE_SCHEMA') from exc
        ids = [case.case_id for case in cases]
        if len(ids) != len(set(ids)):
            raise EvaluationDatasetError('EVALUATION_DUPLICATE_CASE_ID')
        return cases

    @classmethod
    def load_dataset(cls, path: str | Path) -> list[WorkflowCase]:
        try:
            values = json.loads(Path(path).read_text(encoding='utf-8'))
        except json.JSONDecodeError as exc:
            raise EvaluationDatasetError('EVALUATION_INVALID_DATASET_JSON') from exc
        return cls._cases(values)

    async def evaluate_case(self, case: WorkflowCase) -> CaseEvaluation:
        case = self._cases([case])[0]
        start = self.clock()
        # Programming errors/cancellation propagate, never become an empty pass.
        evidence = await self.runtime(case.message, top_k=case.top_k)
        elapsed = (self.clock() - start) * 1000
        if not isfinite(elapsed) or elapsed < 0:
            raise ValueError('EVALUATION_INVALID_CLOCK')
        mismatch, actual_intent = [], None
        try:
            if (not isinstance(evidence, dict) or evidence.get('status') not in
                    {'success', 'clarification', 'failure'} or
                    type(evidence.get('success')) is not bool or
                    evidence['success'] != (evidence['status'] == 'success')):
                raise RuntimeEvidenceError()
            status = evidence['status']
            trace = evidence.get('trace')
            if not isinstance(trace, dict):
                raise RuntimeEvidenceError()
            raw_intent = trace.get('intent')
            if raw_intent is not None:
                if not isinstance(raw_intent, dict):
                    raise RuntimeEvidenceError()
                model = ClarificationResult if raw_intent.get('needs_clarification') is True else ValidatedUserIntent
                actual_intent = model.model_validate(raw_intent)
                if actual_intent.raw_query != case.message or actual_intent.effective_query != case.message:
                    raise RuntimeEvidenceError()
            if status == 'success':
                if actual_intent is None or actual_intent.needs_clarification:
                    raise RuntimeEvidenceError()
                WorkflowResponse.model_validate(evidence.get('response'))
            elif status == 'clarification':
                if (actual_intent is None or not actual_intent.needs_clarification or
                        evidence.get('clarification_question') != actual_intent.clarification_question):
                    raise RuntimeEvidenceError()
            if status != 'success' and evidence.get('response') is not None:
                raise RuntimeEvidenceError()
            error_code = evidence.get('error_code')
            if status == 'failure' and error_code not in {'QUERY_ERROR', 'PLANNER_ERROR', 'WORKFLOW_ERROR', 'AGENT_ERROR'}:
                raise RuntimeEvidenceError()
        except (ValidationError, RuntimeEvidenceError):
            status, error_code, actual_intent = 'failure', 'EVALUATION_INVALID_RUNTIME_EVIDENCE', None
            mismatch.append('runtime_evidence')
        if status != case.expected_status:
            mismatch.append('status')
        if case.expected_error_code is not None and error_code != case.expected_error_code:
            mismatch.append('error_code')
        intent_correct = None
        if case.expected_intent is not None:
            for key in sorted(case.expected_intent.model_fields_set):
                if actual_intent is None or getattr(actual_intent, key, None) != getattr(case.expected_intent, key):
                    mismatch.append('intent.' + key)
            intent_correct = actual_intent is not None and not any(k.startswith('intent.') for k in mismatch)
        return CaseEvaluation(case_id=case.case_id, status=status, passed=not mismatch,
            intent_correct=intent_correct, mismatched_fields=mismatch, latency_ms=elapsed, error_code=error_code)

    async def evaluate(self, dataset: list[WorkflowCase] | str | Path) -> EvaluationReport:
        cases = self.load_dataset(dataset) if isinstance(dataset, (str, Path)) else self._cases(dataset)
        # Sequential, predictable offline execution; no retries, parallel load or writes.
        results = [await self.evaluate_case(case) for case in cases]
        n = len(results)
        latencies = sorted(r.latency_ms for r in results)
        index = (n - 1) * .95 if n else 0
        p95 = (latencies[floor(index)] +
               (latencies[ceil(index)] - latencies[floor(index)]) * (index - floor(index))) if n else None
        checked = [r for r in results if r.intent_correct is not None]
        success = sum(r.status == 'success' for r in results)
        passed = sum(r.passed for r in results)
        return EvaluationReport(total_cases=n, success_count=success,
            failure_count=sum(r.status == 'failure' for r in results),
            clarification_count=sum(r.status == 'clarification' for r in results),
            passed_cases=passed, failed_assertions=n-passed, intent_evaluated_cases=len(checked),
            intent_accuracy=sum(r.intent_correct for r in checked)/len(checked) if checked else None,
            workflow_success_rate=success/n if n else None, case_pass_rate=passed/n if n else None,
            latency_mean=sum(latencies)/n if n else None, latency_p95=p95,
            status='COMPLETE' if n else 'EMPTY', results=results)
