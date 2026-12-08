"""Independent offline Runtime metrics; no hidden re-execution or business writes."""
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from models.workflow_request import WorkflowRequest
from services.workflow_runtime_factory import WorkflowRuntimeError
from evaluation.workflow_evaluator import ExpectedIntent


class RuntimeEvaluationCase(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    case_id: str = Field(min_length=1,max_length=64)
    query: str = Field(max_length=10000)
    expected_status: Literal['success','clarification','failure']
    expected_intent: ExpectedIntent | None = None


class RuntimeEvaluationReport(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    total_cases: int
    passed_cases: int
    intent_accuracy: float | None
    plan_pass_rate: float | None
    response_guard_pass_rate: float | None
    workflow_success_rate: float | None
    clarification_accuracy: float | None
    denominators: dict[str,int]
    results: list[dict]
    evidence_boundary: str = 'offline_injected_services_not_production_traffic'


class WorkflowRuntimeEvaluator:
    def __init__(self, runtime): self.runtime = runtime

    @staticmethod
    def load_cases(path):
        values = json.loads(Path(path).read_text(encoding='utf-8'))
        if not isinstance(values,list) or len(values) > 1000:
            raise ValueError('RUNTIME_EVALUATION_DATASET_INVALID')
        cases = [RuntimeEvaluationCase.model_validate(value) for value in values]
        if len({case.case_id for case in cases}) != len(cases):
            raise ValueError('RUNTIME_EVALUATION_DUPLICATE_ID')
        if any(case.expected_status not in {'success','clarification','failure'} for case in cases):
            raise ValueError('RUNTIME_EVALUATION_EXPECTATION_INVALID')
        return cases

    async def evaluate(self, cases):
        results = []
        for case in cases:
            # Preserve which expectation fields the dataset actually asserts;
            # optional defaults are not additional expected-null constraints.
            case = RuntimeEvaluationCase.model_validate(case.model_dump(exclude_unset=True))
            evidence, status, code, stage = {}, 'failure', None, None
            try:
                request = WorkflowRequest(message=case.query,top_k=3)
            except ValidationError:
                code,stage = 'WORKFLOW_REQUEST_INVALID','REQUEST'
            else:
                try:
                    _,evidence = await self.runtime.execute_with_evidence(request)
                    status = 'success'
                except WorkflowRuntimeError as exc:
                    status = 'clarification' if exc.code == 'WORKFLOW_NEEDS_CLARIFICATION' else 'failure'
                    code,stage,evidence = exc.code,exc.stage,exc.evidence or {}
            actual = evidence.get('intent')
            correct = (all(actual.get(key) == value for key,value in case.expected_intent.model_dump(exclude_unset=True).items())
                       if isinstance(actual,dict) and case.expected_intent is not None else
                       False if case.expected_intent is not None else None)
            stages = evidence.get('stages',{})
            results.append({'case_id':case.case_id,'status':status,'error_code':code,'stage':stage,
                'intent_correct':correct,'plan_guard_pass':stages.get('PLAN_GUARD'),
                'response_guard_pass':stages.get('RESPONSE_GUARD'),
                'clarification_correct':status == 'clarification' if case.expected_status == 'clarification' else None,
                'passed':status == case.expected_status and correct is not False,
                'stages':stages,'degraded_stages':evidence.get('degraded_stages',[])})
        def rate(values): return sum(values)/len(values) if values else None
        intents = [r['intent_correct'] for r in results if r['intent_correct'] is not None]
        plans = [r['plan_guard_pass'] for r in results if r['plan_guard_pass'] is not None]
        guards = [r['response_guard_pass'] for r in results if r['response_guard_pass'] is not None]
        clarification = [r['clarification_correct'] for r in results if r['clarification_correct'] is not None]
        return RuntimeEvaluationReport(total_cases=len(results),passed_cases=sum(r['passed'] for r in results),
            intent_accuracy=rate(intents),plan_pass_rate=rate(plans),response_guard_pass_rate=rate(guards),
            workflow_success_rate=rate([r['status']=='success' for r in results]),
            clarification_accuracy=rate(clarification),results=results,
            denominators={'intent':len(intents),'plan_guard':len(plans),'response_guard':len(guards),
                          'workflow':len(results),'clarification':len(clarification)})
