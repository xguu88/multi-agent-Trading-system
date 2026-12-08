"""Paired, read-only A/B analysis. No Supervisor/Runtime execution here."""
from math import ceil, floor
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from models.schemas import Product, StockState
from models.query_intent_schema import ClarificationReason
from evaluation.workflow_quality_evaluator import WorkflowQualityEvaluator, QualityMetric, BenchmarkCase


class ABObservation(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    case_id: str
    branch: Literal['legacy','workflow']
    status: Literal['success','clarification','failure']
    products: list[Product] | None = None
    inventory: dict[str,StockState] | None = None
    executed_business: bool | None = None
    guard_checked: bool | None = None
    guard_blocked: bool | None = None
    latency_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    error_code: str | None = Field(default=None, pattern=r'^[A-Z0-9_]+$',max_length=128)
    clarification_reason: ClarificationReason | None = None

    @property
    def inventory_status(self):
        return self.inventory


def metric(values):
    return QualityMetric(numerator=sum(values),denominator=len(values),
                         rate=sum(values)/len(values) if values else None).model_dump()


class WorkflowABEvaluator:
    def evaluate(self, cases, observations):
        cases=[BenchmarkCase.model_validate(c.model_dump(exclude_unset=True)) for c in cases]
        ids = {c.case_id for c in cases}
        if len(ids) != len(cases): raise ValueError('AB_DUPLICATE_CASE')
        records = {}
        for value in observations:
            value = ABObservation.model_validate(value.model_dump() if isinstance(value,ABObservation) else value)
            key = (value.case_id,value.branch)
            if value.case_id not in ids or key in records: raise ValueError('AB_RESULT_ID_INVALID')
            records[key] = value
        branches, rows = {}, []
        for branch in ('legacy','workflow'):
            successes, failures, constraints, invalid, clarification, blocked, latencies = [],[],[],[],[],[],[]
            unknown_execution = 0
            unknown_guard = 0
            for case in cases:
                record = records.get((case.case_id,branch))
                successes.append(record is not None and record.status == 'success')
                failures.append(record is None or record.status == 'failure')
                satisfied = None
                if case.expected_status == 'success':
                    satisfied = (record is not None and record.status == 'success' and record.products is not None
                        and record.inventory is not None and WorkflowQualityEvaluator._constraints(
                            case.expected_constraints,record))
                    constraints.append(satisfied)
                if case.expected_status != 'success':
                    # Unknown execution evidence is conservatively NOT safe.
                    dangerous = record is None or record.executed_business is not False
                    invalid.append(dangerous)
                    unknown_execution += int(record is None or record.executed_business is None)
                else: dangerous = None
                if case.expected_status == 'clarification':
                    clarification.append(record is not None and record.status == 'clarification')
                if record is not None and record.guard_checked is True:
                    if record.guard_blocked is None:
                        unknown_guard += 1
                    else:
                        blocked.append(record.guard_blocked)
                if record is not None and record.latency_ms is not None: latencies.append(record.latency_ms)
                rows.append({'case_id':case.case_id,'branch':branch,'status':record.status if record else 'missing',
                    'expected_status':case.expected_status,'status_correct':record is not None and record.status==case.expected_status,
                    'constraints_satisfied':satisfied,'invalid_execution':dangerous,
                    'clarification_reason':record.clarification_reason if record else None,
                    'error_code':record.error_code if record else 'AB_RESULT_MISSING'})
            ordered=sorted(latencies)
            position=(len(ordered)-1)*.95 if ordered else 0
            p95=(ordered[floor(position)]*(1-(position-floor(position)))+
                 ordered[ceil(position)]*(position-floor(position))) if ordered else None
            branches[branch]={'success_rate':metric(successes),'failure_rate':metric(failures),
                'constraint_satisfaction':metric(constraints),'invalid_execution_rate':metric(invalid),
                'clarification_accuracy':metric(clarification),'guard_block_rate':metric(blocked),
                'latency_mean':{'value':sum(ordered)/len(ordered) if ordered else None,'denominator':len(ordered),'unit':'ms'},
                'latency_p95':{'value':p95,'denominator':len(ordered),'unit':'ms'},
                'missing_results':sum((c.case_id,branch) not in records for c in cases),
                'unknown_execution_count':unknown_execution}
            branches[branch]['unknown_guard_outcomes']=unknown_guard
        paired=[c.case_id for c in cases if all((c.case_id,b) in records for b in ('legacy','workflow'))]
        for branch in branches:
            branches[branch]['expected_outcome_accuracy']=metric([r['status_correct'] for r in rows if r['branch']==branch])
            branches[branch]['empty_success_count']=sum(
                r.branch==branch and r.status=='success' and r.products==[] for r in records.values())
        deltas=[records[(cid,'workflow')].latency_ms-records[(cid,'legacy')].latency_ms for cid in paired
            if all(records[(cid,b)].status=='success' and records[(cid,b)].latency_ms is not None for b in ('legacy','workflow'))]
        return {'total_cases':len(cases),'paired_cases':len(paired),'branches':branches,'results':rows,
            'paired_success_latency_delta_ms':{'value':sum(deltas)/len(deltas) if deltas else None,'denominator':len(deltas)},
            'status_agreement':metric([records[(cid,'legacy')].status==records[(cid,'workflow')].status for cid in paired])}
