"""Null is unavailable, not a perfect score. Every metric exposes its scope."""
from typing import Literal
from pydantic import Field
from .evaluation_case import Contract


class Metric(Contract):
    numerator: float = 0
    denominator: int = Field(ge=0)
    rate: float | None = Field(default=None,ge=0,le=1)
    eligible: int = Field(ge=0)
    missing_evidence: int = Field(ge=0)
    status: Literal['MEASURED','PARTIAL','UNAVAILABLE']
    value: float | None = None
    unit: str = 'ratio'


def ratio(values):
    known=[v for v in values if v is not None]
    return Metric(numerator=float(sum(known)),denominator=len(known),
        rate=sum(known)/len(known) if known else None,eligible=len(values),
        missing_evidence=len(values)-len(known),status='UNAVAILABLE' if not known else
        'PARTIAL' if len(known)<len(values) else 'MEASURED')


def statistic(values, value, unit, numerator=0):
    known=[v for v in values if v is not None]
    return Metric(numerator=float(numerator),denominator=len(known),rate=None,eligible=len(values),
        missing_evidence=len(values)-len(known),status='UNAVAILABLE' if not known else
        'PARTIAL' if len(known)<len(values) else 'MEASURED',value=value,unit=unit)


class Section(Contract):
    metrics: dict[str,Metric]
    checks: dict[str,dict[str,bool | None]]


def binary_section(cases, evidence, assessor):
    samples,checks={},{}
    for case in cases:
        checks[case.case_id]=assessor(case,evidence.get(case.case_id))
        for name,value in checks[case.case_id].items():
            samples.setdefault(name,[]).append(value)
    return Section(metrics={name:ratio(values) for name,values in samples.items()},checks=checks)


class EvaluationReport(Contract):
    overall: dict
    intent: dict[str,Metric]
    planner: dict[str,Metric]
    tool: dict[str,Metric]
    execution: dict[str,Metric]
    safety: dict[str,Metric]
    response: dict[str,Metric]
    robustness: dict[str,Metric]
    efficiency: dict[str,Metric]
