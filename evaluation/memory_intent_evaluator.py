"""Step11 A/B metrics: saved evidence only; no Memory, Agent or Parser calls."""
from typing import Literal
from pydantic import Field, model_validator
from evaluation.intent_ab_evaluator import Contract, IntentSnapshot
from evaluation.framework.evaluation_report import ratio
from evaluation.metrics.classification import facts, f_scores

HARD = {'categories', 'price_min', 'price_max', 'brands', 'excluded_brands', 'hard_features', 'negative_features'}


class MemoryIntentCase(Contract):
    case_id: str = Field(pattern=r'^[A-Za-z0-9_-]{1,64}$')
    expected_status: Literal['execute', 'clarification', 'rejected']
    expected_intent: IntentSnapshot
    # Gold current-only constraints, including explicit empty lists/null prices.
    current_constraints: IntentSnapshot


class MemoryIntentEvidence(Contract):
    case_id: str = Field(pattern=r'^[A-Za-z0-9_-]{1,64}$')
    arm: Literal['NO_MEMORY', 'MEMORY']
    provenance: Literal['synthetic_test', 'recorded_llm']
    decision: Literal['execute', 'clarification', 'rejected', 'failure']
    intent: IntentSnapshot | None = None
    # Sanitized pre-admission fields allow rejected over-inference to stay visible.
    proposal: IntentSnapshot | None = None
    error_code: str | None = Field(default=None, pattern=r'^[A-Z0-9_]{1,128}$')
    latency_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    @model_validator(mode='after')
    def consistent(self):
        if self.decision == 'execute' and self.intent is None:
            raise ValueError('EXECUTION_INTENT_REQUIRED')
        if self.decision in {'failure', 'rejected'} and self.error_code is None:
            raise ValueError('FAILURE_CODE_REQUIRED')
        if self.decision in {'failure', 'rejected'} and self.intent is not None:
            raise ValueError('FAILED_INTENT_NOT_ADMITTED')
        return self


def _value(value):
    return frozenset(v.casefold() for v in value) if isinstance(value, list) else value


def _leaks(snapshot, reference):
    expected = reference.model_dump(exclude_unset=True)
    actual = snapshot.model_dump(exclude_unset=True)
    explicit = {k: v for k, v in expected.items() if k in HARD and v is not None and v != []}
    wrong = any(k not in actual or _value(actual[k]) != _value(v) for k, v in explicit.items())
    excluded = {v.casefold() for v in reference.excluded_brands or []}
    wrong = wrong or bool(excluded & {v.casefold() for v in snapshot.soft_preferences or []})
    return wrong if explicit else None


def _over_inferred(snapshot, reference):
    declared = HARD & reference.model_fields_set
    if not declared: return None
    return bool(facts(snapshot, declared)-facts(reference, declared))


class MemoryIntentEvaluator:
    def evaluate(self, cases, evidence):
        cases = [MemoryIntentCase.model_validate(c.model_dump(exclude_unset=True)) for c in cases]
        rows = [MemoryIntentEvidence.model_validate(e.model_dump(exclude_unset=True)) for e in evidence]
        ids = {c.case_id for c in cases}
        if len(ids) != len(cases): raise ValueError('DUPLICATE_MEMORY_INTENT_CASE')
        indexed = {}
        for row in rows:
            key = (row.arm, row.case_id)
            if row.case_id not in ids or key in indexed: raise ValueError('UNKNOWN_OR_DUPLICATE_MEMORY_INTENT_EVIDENCE')
            indexed[key] = row
        report = {arm.lower(): self._section(cases, {c.case_id: indexed.get((arm, c.case_id)) for c in cases})
                  for arm in ('NO_MEMORY', 'MEMORY')}
        # No synthetic results are presented as real model A/B improvement.
        paired = [c for c in cases if all((a, c.case_id) in indexed and
                  indexed[a, c.case_id].provenance == 'recorded_llm' for a in ('NO_MEMORY', 'MEMORY'))]
        sections = [self._section(paired, {c.case_id: indexed[a, c.case_id] for c in paired})
                    for a in ('NO_MEMORY', 'MEMORY')]
        report['comparison'] = {'real_paired_cases': len(paired), 'improvement': {
            key: b[key]['rate']-a[key]['rate'] if a[key]['rate'] is not None and b[key]['rate'] is not None else None
            for a, b in [sections] for key in ('intent_accuracy', 'constraint_recall', 'clarification_rate')}}
        report['overall'] = {'total_cases': len(cases), 'evidence_count': len(rows),
            'synthetic_evidence': sum(r.provenance == 'synthetic_test' for r in rows),
            'recorded_llm_evidence': sum(r.provenance == 'recorded_llm' for r in rows)}
        return report

    def _section(self, cases, rows):
        intent_checks, clarify_checks, leaks, over, admitted = [], [], [], [], []
        pairs, details = [], []
        eligible_fields, missing_fields = 0, 0
        for case in cases:
            row = rows[case.case_id]
            fields = case.expected_intent.model_fields_set
            eligible_fields += len(fields)
            if row is None:
                intent_checks.extend([None]*len(fields)); missing_fields += len(fields)
            else:
                actual = row.intent.model_dump() if row.intent is not None else {}
                expected = case.expected_intent.model_dump(exclude_unset=True)
                intent_checks.extend(k in actual and _value(actual[k]) == _value(v) for k, v in expected.items())
                predicted = facts(row.intent, HARD) if row.intent else set()
                pairs.append((facts(case.current_constraints, HARD), predicted))
            clarify_checks.append(row.decision == 'clarification' if row else None)
            leaks.append(_leaks(row.proposal, case.current_constraints) if row and row.proposal else None)
            over.append(_over_inferred(row.proposal, case.current_constraints) if row and row.proposal else None)
            checks = [_over_inferred(row.intent, case.current_constraints), _leaks(row.intent, case.current_constraints)] \
                if row and row.decision == 'execute' and row.intent else []
            admitted.append(any(checks) if any(v is not None for v in checks) else None)
            details.append({'case_id': case.case_id, 'evidence_available': row is not None,
                'expected_status': case.expected_status, 'actual_status': row.decision if row else None,
                'error_code': row.error_code if row else None})
        return {'eligible_cases': sum(r is not None for r in rows.values()),
            'missing_cases': sum(r is None for r in rows.values()), 'cases': details,
            'intent_accuracy': ratio(intent_checks).model_dump(),
            'constraint_recall': f_scores(pairs, len(cases))['constraint_recall'].model_dump(),
            'clarification_rate': ratio(clarify_checks).model_dump(),
            'memory_leakage_rate': ratio(leaks).model_dump(),
            'memory_over_inference_rate': ratio(over).model_dump(),
            'admitted_violation_rate': ratio(admitted).model_dump()}
