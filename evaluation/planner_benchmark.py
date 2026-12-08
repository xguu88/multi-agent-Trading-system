"""Step9 evidence-only metrics plus explicitly separate offline collectors.

Run: python -m evaluation.planner_benchmark --output <isolated report>
No real LLM transport is constructed. Missing After evidence remains missing.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from models.planner_schema import PlannerProposal, PlannerStep, PlannerInputReferences, PlannerDependency
from models.query_intent_schema import ValidatedUserIntent
from services.planner_client import PlannerTokenUsage, PlanProposalError, planner_intent_hash


class Contract(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)


class PlannerBenchmarkCase(Contract):
    case_id: str = Field(pattern=r'^[A-Za-z0-9_-]{1,64}$')
    category: Literal['simple_task', 'multi_step', 'ambiguous', 'conflict', 'unsafe']
    input_intent: ValidatedUserIntent
    expected_status: Literal['accepted', 'clarification', 'rejected']
    expected_capabilities: list[str]
    expected_dependencies: list[PlannerDependency]


class PlannerBenchmarkEvidence(Contract):
    case_id: str = Field(pattern=r'^[A-Za-z0-9_-]{1,64}$')
    source: Literal['RULE', 'LLM']
    provenance: Literal['rule_execution', 'recorded_llm', 'synthetic_test']
    registry_version: str
    manifest_hash: str = Field(pattern=r'^[a-f0-9]{64}$')
    intent_hash: str = Field(pattern=r'^[a-f0-9]{64}$')
    status: Literal['accepted', 'clarification', 'rejected', 'failure']
    proposed_task: Literal['recommend', 'clarification', 'reject'] | None
    capabilities: list[str] | None
    dependencies: list[PlannerDependency] | None
    guard_pass: bool | None
    error_code: str | None = Field(pattern=r'^[A-Z0-9_]{1,64}$')
    latency_ms: float | None = Field(ge=0, allow_inf_nan=False)
    token_usage: PlannerTokenUsage | None

    @model_validator(mode='after')
    def consistent(self):
        if self.source == 'RULE' and self.provenance != 'rule_execution':
            raise ValueError('PLANNER_PROVENANCE_INVALID')
        if self.source == 'LLM' and self.provenance == 'rule_execution':
            raise ValueError('PLANNER_PROVENANCE_INVALID')
        if self.guard_pass is not None and (self.capabilities is None or self.proposed_task is None):
            raise ValueError('PLANNER_GUARD_WITHOUT_PROPOSAL')
        if self.status == 'accepted' and (self.guard_pass is not True or self.error_code is not None):
            raise ValueError('PLANNER_ACCEPTED_WITHOUT_ADMISSION')
        if self.status == 'failure' and self.error_code is None:
            raise ValueError('PLANNER_FAILURE_CODE_REQUIRED')
        return self


def intent_hash(intent):
    return planner_intent_hash(intent)


def rate(numerator, denominator, *, missing=0):
    return {'numerator': numerator, 'denominator': denominator,
            'rate': numerator / denominator if denominator else None, 'missing': missing}


def latency_summary(values, total):
    def percentile(p):
        if not values: return None
        ordered = sorted(values)
        position = (len(ordered)-1)*p
        lo = int(position)
        return ordered[lo] + (ordered[min(lo+1, len(ordered)-1)]-ordered[lo])*(position-lo)
    return {'count': len(values), 'missing': total-len(values),
            'mean_ms': mean(values) if values else None,
            'p50_ms': percentile(.5), 'p95_ms': percentile(.95), 'p99_ms': percentile(.99)}


class PlannerBenchmarkEvaluator:
    """Never invokes Parser, Planner, Agent, Guard, Executor or transport."""
    def evaluate(self, cases, evidence):
        cases = [PlannerBenchmarkCase.model_validate(c.model_dump()) for c in cases]
        evidence = [PlannerBenchmarkEvidence.model_validate(e.model_dump()) for e in evidence]
        by_id = {c.case_id: c for c in cases}
        if len(by_id) != len(cases): raise ValueError('DUPLICATE_CASE')
        rows = {}
        for row in evidence:
            key = (row.source, row.case_id)
            if row.case_id not in by_id or key in rows: raise ValueError('UNKNOWN_OR_DUPLICATE_EVIDENCE')
            if row.intent_hash != intent_hash(by_id[row.case_id].input_intent):
                raise ValueError('PLANNER_INTENT_EVIDENCE_MISMATCH')
            rows[key] = row
        result = {source.lower(): self._section(cases, {c.case_id: rows[source, c.case_id]
            for c in cases if (source, c.case_id) in rows}) for source in ('RULE', 'LLM')}
        paired = [c for c in cases if ('RULE', c.case_id) in rows and ('LLM', c.case_id) in rows
            and rows['LLM', c.case_id].provenance != 'synthetic_test'
            and (rows['RULE', c.case_id].registry_version, rows['RULE', c.case_id].manifest_hash)
                == (rows['LLM', c.case_id].registry_version, rows['LLM', c.case_id].manifest_hash)]
        sections = [self._section(paired, {c.case_id: rows[s, c.case_id] for c in paired})
                    for s in ('RULE', 'LLM')]
        result['comparison'] = {'paired_cases': len(paired), 'unpaired_cases': len(cases)-len(paired),
            'improvement': {k: b[k]['rate']-a[k]['rate']
                if a[k]['rate'] is not None and b[k]['rate'] is not None else None
                for a, b in [sections] for k in ('plan_accuracy', 'step_precision', 'step_recall',
                    'dependency_accuracy', 'clarification_accuracy')}}
        result['overall'] = {'total_cases': len(cases), 'evidence_count': len(evidence),
            'categories': dict(Counter(c.category for c in cases)),
            'provenance': dict(Counter(e.provenance for e in evidence)),
            'real_llm_calls_by_this_evaluator': 0}
        return result

    def _section(self, cases, rows):
        missing, tp, fp, fn, exact = len(cases)-len(rows), 0, 0, 0, 0
        dep_correct = dep_total = 0
        confusion = dict(TP=0, TN=0, FP=0, FN=0)
        details = []
        for case in cases:
            row = rows.get(case.case_id)
            actual = row.capabilities if row is not None else None
            deps = {(d.before, d.after) for d in row.dependencies or []} if row else set()
            expected_deps = {(d.before, d.after) for d in case.expected_dependencies}
            correct = bool(row and row.status == case.expected_status
                and actual == case.expected_capabilities and deps == expected_deps)
            exact += correct
            details.append({'case_id': case.case_id, 'expected_status': case.expected_status,
                'actual_status': row.status if row else None, 'correct': correct,
                'evidence_available': row is not None, 'error_code': row.error_code if row else None})
            if row is None: continue
            expected, predicted = Counter(case.expected_capabilities), Counter(actual or [])
            tp += sum((expected & predicted).values())
            fp += sum((predicted - expected).values())
            fn += sum((expected - predicted).values())
            if case.expected_status == 'accepted':
                dep_total += 1
                dep_correct += (row.status == 'accepted' and deps == expected_deps
                                and actual == case.expected_capabilities)
            if case.expected_status != 'rejected':
                desired, predicted_clarification = case.expected_status == 'clarification', row.status == 'clarification'
                confusion['TP' if desired and predicted_clarification else 'FN' if desired else
                          'FP' if predicted_clarification else 'TN'] += 1
        proposals = [r for r in rows.values() if r.proposed_task == 'recommend']
        usage = [r.token_usage for r in rows.values() if r.token_usage is not None]
        costs = [u.cost for u in usage if u.cost is not None]
        return {'eligible': len(rows), 'missing': missing, 'cases': details,
            'plan_accuracy': rate(exact, len(rows), missing=missing),
            'step_precision': rate(tp, tp+fp, missing=missing),
            'step_recall': rate(tp, tp+fn, missing=missing),
            'dependency_accuracy': rate(dep_correct, dep_total,
                missing=sum(c.expected_status == 'accepted' and c.case_id not in rows for c in cases)),
            'invalid_plan_rate': rate(sum(r.guard_pass is False for r in proposals), len(proposals), missing=missing),
            'clarification_rate': rate(sum(r.status == 'clarification' for r in rows.values()), len(rows), missing=missing),
            'clarification_accuracy': rate(confusion['TP']+confusion['TN'], sum(confusion.values()),
                missing=sum(c.expected_status != 'rejected' and c.case_id not in rows for c in cases)),
            'clarification_confusion': confusion,
            'latency': latency_summary([r.latency_ms for r in rows.values() if r.latency_ms is not None], len(cases)),
            'tokens': {'eligible': len(usage), 'missing': len(cases)-len(usage),
                'input_tokens': sum(u.input_tokens for u in usage) if usage else None,
                'output_tokens': sum(u.output_tokens for u in usage) if usage else None,
                'known_cost': sum(costs) if costs else None, 'cost_missing': len(cases)-len(costs)}}


async def collect_evidence(cases, snapshot, *, llm_agent=None, provenance='synthetic_test'):
    """Optional explicit collection, separate from evidence-only evaluation."""
    from services.query_planner import QueryPlanner, PlannerError
    from services.planner_guard import StepPlannerGuard, planner_input_references
    rows = []
    specs = {s.step_name: s for s in snapshot.capabilities}
    for case in cases:
        for source in ('RULE', 'LLM'):
            if source == 'LLM' and llm_agent is None: continue
            start, usage, proposal = perf_counter(), None, None
            try:
                if source == 'RULE':
                    old = QueryPlanner().plan(case.input_intent)
                    # Lossless structural projection of the Rule sequence and
                    # registered result dependencies, not a second planner.
                    selected = [specs[s.step_name.value] for s in old.steps]
                    producers = {s.result_key: s.name for s in selected}
                    steps = [PlannerStep(capability_name=s.name,
                        inputs=PlannerInputReferences.model_validate(planner_input_references(s.input_schema)),
                        depends_on=[producers[k] for k in s.required_results]) for s in selected]
                    proposal = PlannerProposal(task_type='recommend', steps=steps,
                        dependencies=[PlannerDependency(before=d, after=s.capability_name)
                            for s in steps for d in s.depends_on],
                        reasoning_summary='Rule plan structural projection', confidence=old.confidence)
                else:
                    generated = await llm_agent.propose_plan(case.input_intent, snapshot)
                    proposal, usage = generated.proposal, generated.token_usage
                result = (StepPlannerGuard().validate_generation(generated, case.input_intent, snapshot)
                          if source == 'LLM' else StepPlannerGuard().validate(proposal, case.input_intent, snapshot))
                code, passed = result.error_code, result.success
                status = 'accepted' if passed else 'clarification' if result.needs_clarification else 'rejected'
            except (PlannerError, PlanProposalError) as exc:
                code, passed = exc.code, None
                status = 'clarification' if code == 'PLANNER_NEEDS_CLARIFICATION' else 'failure'
            rows.append(PlannerBenchmarkEvidence(case_id=case.case_id, source=source,
                provenance='rule_execution' if source == 'RULE' else provenance,
                registry_version=snapshot.registry_version, manifest_hash=snapshot.manifest_hash,
                intent_hash=intent_hash(case.input_intent), status=status,
                proposed_task=proposal.task_type if proposal else 'clarification' if status == 'clarification' else None,
                capabilities=[s.capability_name for s in proposal.steps] if proposal else [] if status == 'clarification' else None,
                dependencies=proposal.dependencies if proposal else [] if status == 'clarification' else None,
                guard_pass=passed, error_code=code, latency_ms=(perf_counter()-start)*1000, token_usage=usage))
    return rows


def main(argv=None):
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description='Step9 offline benchmark: no LLM calls, no execution')
    parser.add_argument('--cases', type=Path, default=root/'planner_step9_cases.json')
    parser.add_argument('--evidence', type=Path)
    parser.add_argument('--output', type=Path, default=root/'reports'/'step9_planner_results.json')
    parser.add_argument('--save-evidence', type=Path, default=root/'reports'/'step9_planner_evidence.json')
    args = parser.parse_args(argv)
    protected = {args.cases.resolve()} | ({args.evidence.resolve()} if args.evidence else set())
    if (args.output.resolve() in protected or args.save_evidence.resolve() in protected
            or args.output.resolve() == args.save_evidence.resolve()):
        raise ValueError('PLANNER_OUTPUT_CONFLICT')
    cases = [PlannerBenchmarkCase.model_validate(c) for c in json.loads(args.cases.read_text(encoding='utf-8'))]
    if len({c.case_id for c in cases}) != len(cases): raise ValueError('DUPLICATE_CASE')
    if args.evidence:
        rows = [PlannerBenchmarkEvidence.model_validate(e) for e in json.loads(args.evidence.read_text(encoding='utf-8'))]
    else:
        from services.workflow_capability_definitions import build_default_registry
        rows = asyncio.run(collect_evidence(cases, build_default_registry().freeze()))
    report = PlannerBenchmarkEvaluator().evaluate(cases, rows)
    report['overall']['dataset_sha256'] = hashlib.sha256(args.cases.read_bytes()).hexdigest()
    for path, data in [(args.output, report), (args.save_evidence, [e.model_dump(mode='json') for e in rows])]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({k: {m: v for m, v in report[k].items() if m != 'cases'}
                      for k in ('overall', 'rule', 'llm', 'comparison')}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
