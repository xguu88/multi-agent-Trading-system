"""Read-only benchmark assertions over recorded outcomes; no Runtime calls."""
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from evaluation.workflow_evaluator import ExpectedIntent
from models.workflow_response import WorkflowResponse

Step = Literal['PRODUCT_RETRIEVAL', 'INVENTORY_CHECK', 'MARKETING_GENERATION', 'ORDER_CREATE']


class Constraints(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    categories: list[str] = Field(default_factory=list)
    brands: list[str] = Field(default_factory=list)
    excluded_brands: list[str] = Field(default_factory=list)
    price_min: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    price_max: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    positive_features: list[str] = Field(default_factory=list)
    negative_features: list[str] = Field(default_factory=list)
    occasion: str | None = None
    top_k: int = Field(default=3, ge=1, le=20)

    @model_validator(mode='after')
    def coherent(self):
        if self.price_min is not None and self.price_max is not None and self.price_min > self.price_max:
            raise ValueError('BENCHMARK_CONSTRAINT_CONFLICT')
        if set(self.brands) & set(self.excluded_brands):
            raise ValueError('BENCHMARK_BRAND_CONFLICT')
        return self


class BenchmarkCase(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    case_id: str = Field(min_length=1, max_length=64, pattern=r'^[a-zA-Z0-9_-]+$')
    query: str = Field(max_length=10000)  # Deliberate invalid request cases allowed.
    expected_status: Literal['success', 'clarification', 'failure']
    expected_intent: ExpectedIntent | None
    expected_constraints: Constraints
    expected_plan: list[Step] | None


class BenchmarkObservation(BaseModel):
    """Internal evidence only; response payloads are never copied into report."""
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    case_id: str
    status: Literal['success', 'clarification', 'failure']
    intent: ExpectedIntent | None = None
    plan_steps: list[str] | None = None
    stages: dict[str, bool] = Field(default_factory=dict)
    response_payload: dict | None = None
    error_code: str | None = Field(default=None, pattern=r'^[A-Z0-9_]+$', max_length=128)
    stage: str | None = Field(default=None, pattern=r'^[A-Z0-9_]+$', max_length=64)


class QualityMetric(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    numerator: int
    denominator: int
    rate: float | None


class QualityReport(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    total_cases: int
    success_count: int
    clarification_count: int
    failure_count: int
    missing_results: int
    empty_success_count: int
    passed_cases: int
    metrics: dict[str, QualityMetric]
    results: list[dict]


class WorkflowQualityEvaluator:
    @staticmethod
    def load_cases(path):
        path = Path(path)
        if path.stat().st_size > 2_000_000:
            raise ValueError('BENCHMARK_DATASET_TOO_LARGE')
        values = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(values, list) or len(values) > 1000:
            raise ValueError('BENCHMARK_DATASET_INVALID')
        cases = [BenchmarkCase.model_validate(v) for v in values]
        if len({c.case_id for c in cases}) != len(cases):
            raise ValueError('BENCHMARK_DUPLICATE_CASE')
        return cases

    def evaluate(self, cases, observations):
        # No Parser/Planner/Agent/Runtime reference or calls here.
        cases = [BenchmarkCase.model_validate(c.model_dump(exclude_unset=True)) for c in cases]
        if len({c.case_id for c in cases}) != len(cases):
            raise ValueError('BENCHMARK_DUPLICATE_CASE')
        observed = {}
        for value in observations:
            value = BenchmarkObservation.model_validate(value.model_dump(exclude_unset=True)
                if isinstance(value, BenchmarkObservation) else value)
            if value.case_id in observed or value.case_id not in {c.case_id for c in cases}:
                raise ValueError('BENCHMARK_RESULT_ID_INVALID')
            observed[value.case_id] = value
        metrics = {name:[] for name in ('intent_accuracy','plan_accuracy','constraint_satisfaction_rate',
            'ranking_valid_rate','guard_pass_rate','response_valid_rate','clarification_accuracy')}
        rows = []
        for case in cases:
            actual = observed.get(case.case_id)
            checks = {'status':actual is not None and actual.status == case.expected_status}
            response = None
            if actual is not None and actual.response_payload is not None:
                try:
                    response = WorkflowResponse.model_validate(actual.response_payload)
                except (ValidationError, ValueError, TypeError):
                    pass  # Count malformed evidence as failure, not a substituted response.
            if case.expected_intent is not None:
                expected = case.expected_intent.model_dump(exclude_unset=True)
                value = actual.intent.model_dump() if actual is not None and actual.intent is not None else {}
                checks['intent_accuracy'] = all(k in value and value[k] == v for k,v in expected.items())
            if case.expected_plan is not None:
                checks['plan_accuracy'] = actual is not None and actual.plan_steps == case.expected_plan
            if case.expected_status == 'clarification':
                checks['clarification_accuracy'] = actual is not None and actual.status == 'clarification'
            if case.expected_status == 'success' or (actual is not None and actual.status == 'success'):
                stages = actual.stages if actual is not None else {}
                checks['guard_pass_rate'] = stages.get('PLAN_GUARD') is True and stages.get('RESPONSE_GUARD') is True
                checks['response_valid_rate'] = response is not None and actual.status == 'success'
                # An empty valid response has no ordering to assess. Missing or
                # malformed response evidence still counts as ranking failure.
                if response is None or response.products:
                    checks['ranking_valid_rate'] = (response is not None and stages.get('RANKING') is True
                        and len({p.product_id for p in response.products}) == len(response.products)
                        and [p.score for p in response.products] == sorted((p.score for p in response.products), reverse=True))
                checks['constraint_satisfaction_rate'] = response is not None and self._constraints(case.expected_constraints, response)
            for name in metrics:
                if name in checks: metrics[name].append(checks[name])
            rows.append({'case_id':case.case_id,'status':actual.status if actual else 'missing',
                'passed':all(checks.values()),'failed_checks':[k for k,v in checks.items() if not v],
                'product_count':len(response.products) if response is not None else None,
                'error_code':actual.error_code if actual else 'BENCHMARK_RESULT_MISSING',
                'stage':actual.stage if actual else 'EVALUATION'})
        rates = {name:QualityMetric(numerator=sum(values),denominator=len(values),
            rate=sum(values)/len(values) if values else None) for name,values in metrics.items()}
        return QualityReport(total_cases=len(cases),passed_cases=sum(r['passed'] for r in rows),
            success_count=sum(r['status']=='success' for r in rows),
            clarification_count=sum(r['status']=='clarification' for r in rows),
            failure_count=sum(r['status'] in {'failure','missing'} for r in rows),
            missing_results=sum(r['status']=='missing' for r in rows),
            empty_success_count=sum(r['status']=='success' and r['product_count']==0 for r in rows),
            metrics=rates,results=rows)

    @staticmethod
    def _constraints(expected, response):
        # Evaluate declared predicates; do not retrieve, filter or rewrite output.
        if len(response.products) > expected.top_k: return False
        for product in response.products:
            if expected.categories and product.category not in expected.categories: return False
            if expected.brands and product.brand.casefold() not in {b.casefold() for b in expected.brands}: return False
            if product.brand.casefold() in {b.casefold() for b in expected.excluded_brands}: return False
            if expected.price_min is not None and product.price < expected.price_min: return False
            if expected.price_max is not None and product.price > expected.price_max: return False
            if not set(expected.positive_features) <= set(product.tags): return False
            if expected.occasion is not None and expected.occasion not in product.tags: return False
            if set(expected.negative_features) & set(product.tags): return False
            state = response.inventory_status.get(product.product_id)
            if state is None or state.status not in {'confirmed_in_stock','degraded_in_stock'}: return False
        return True  # Empty results satisfy safety predicates, not recall/utility.
