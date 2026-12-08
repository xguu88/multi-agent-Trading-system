"""Evidence-only RAG metrics; CLI collector performs static retrieval, never LLM.

Missing Planner/Guard observations stay unavailable. Retrieved names are NOT
Planner selections. Fixed-list baseline is a controlled experiment, not a claim
that the existing Planner historically used a fixed list.
"""
from collections import Counter
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Literal

from pydantic import Field, model_validator

from models.capability_knowledge import KnowledgeModel, CapabilityKnowledgeError
from models.workflow_capability_schema import Identifier, StepIdentifier

ROOT = Path(__file__).resolve().parents[1]


class CapabilityKnowledgeRAGEvaluator:
    """Step13 separate evidence-only API; never retrieves or runs a Planner."""
    def evaluate(self,cases,evidence):
        from evaluation.capability_knowledge_evidence import KnowledgeRAGCase,KnowledgeRAGEvidence
        cases=[KnowledgeRAGCase.model_validate(c.model_dump()) for c in cases]
        rows=[KnowledgeRAGEvidence.model_validate(e.model_dump()) for e in evidence]
        ids={c.case_id for c in cases}
        if len(ids)!=len(cases): raise ValueError('RAG_DUPLICATE_CASE')
        indexed={}
        for row in rows:
            key=row.source,row.case_id
            if row.case_id not in ids or key in indexed: raise ValueError('RAG_UNKNOWN_OR_DUPLICATE_EVIDENCE')
            indexed[key]=row
        report={arm.lower():self._section(cases,indexed,arm) for arm in ('BEFORE','AFTER')}
        paired=[c for c in cases if all((a,c.case_id) in indexed and self._matches(indexed[a,c.case_id],c)
            and indexed[a,c.case_id].provenance=='recorded_llm' for a in ('BEFORE','AFTER'))]
        a,b=[self._section(paired,indexed,arm) for arm in ('BEFORE','AFTER')]
        report['comparison']={'real_paired_cases':len(paired),'plan_improvement':
            b['plan_accuracy']['rate']-a['plan_accuracy']['rate'] if a['plan_accuracy']['rate'] is not None
            and b['plan_accuracy']['rate'] is not None else None}
        report['overall']={'total_cases':len(cases),'evidence_count':len(rows),
            'recorded_llm_evidence':sum(r.provenance=='recorded_llm' for r in rows),
            'synthetic_evidence':sum(r.provenance=='synthetic_test' for r in rows)}
        return report

    @staticmethod
    def _matches(row,case):
        return (row.registry_version,row.manifest_hash,row.intent_hash)==(
            case.snapshot.registry_version,case.snapshot.manifest_hash,case.intent_hash)

    def _section(self,cases,rows,arm):
        from evaluation.framework.evaluation_report import ratio
        plans=[];grounded=[];dependency=[];details=[]
        recalled=gold_count=recall_cases=unknown=selected_count=selected_cases=0
        for case in cases:
            row=rows.get((arm,case.case_id));matched=row is not None and self._matches(row,case)
            accuracy=ground=dep=None
            if matched:
                if row.retrieved is not None:
                    found={e.document_id for e in row.retrieved}
                    recalled+=len(set(case.expected_document_ids)&found)
                    gold_count+=len(set(case.expected_document_ids));recall_cases+=1
                if row.status is not None:
                    accuracy=row.selected_capabilities==case.expected_capabilities and row.status==case.expected_status
                if row.selected_capabilities:
                    names=row.selected_capabilities
                    specs={s.name:s for s in case.snapshot.capabilities}
                    unknown+=sum(n not in specs for n in names);selected_count+=len(names);selected_cases+=1
                    if row.retrieved is not None:
                        ground=set(names)<={e.capability for e in row.retrieved}
                    if all(n in specs for n in names):
                        produced=set();dep=False
                        for n in names:
                            spec=specs[n]
                            if not set(spec.required_results)<=produced or spec.result_key in produced: dep=True
                            produced.add(spec.result_key)
            plans.append(accuracy);grounded.append(ground);dependency.append(dep)
            details.append({'case_id':case.case_id,'evidence_available':row is not None,'fingerprint_match':matched,
                'status':row.status if row else None,'error_code':row.error_code if row else None})
        def fraction(n,d,observed):
            return dict(numerator=n,denominator=d,rate=n/d if d else None,eligible=len(cases),
                missing_evidence=len(cases)-observed)
        return {'retrieval_recall':fraction(recalled,gold_count,recall_cases),
            'knowledge_grounded_plan_rate':ratio(grounded).model_dump(),
            'hallucinated_capability_rate':fraction(unknown,selected_count,selected_cases),
            'dependency_error_rate':ratio(dependency).model_dump(),
            'plan_accuracy':ratio(plans).model_dump(),'cases':details}


class CapabilityRAGCase(KnowledgeModel):
    case_id: Identifier
    category: Literal['capability_selection', 'dependencies', 'illegal_capability',
                      'multi_step', 'unknown']
    task_description: str = Field(min_length=1, max_length=2000)
    expected_capabilities: list[StepIdentifier] = Field(max_length=10)
    expected_status: Literal['recommend', 'reject', 'unknown']

    @model_validator(mode='after')
    def unique_expected(self):
        if len(set(self.expected_capabilities)) != len(self.expected_capabilities):
            raise ValueError('RAG_CASE_DUPLICATE_CAPABILITY')
        return self


class RAGTokenUsage(KnowledgeModel):
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)


class CapabilityRAGEvidence(KnowledgeModel):
    case_id: Identifier
    source: Literal['BEFORE', 'AFTER']
    retrieved_capabilities: list[StepIdentifier] | None
    planner_selected_capabilities: list[StepIdentifier] | None = None
    registry_version: Identifier
    manifest_hash: str = Field(pattern=r'^[a-f0-9]{64}$')
    knowledge_version: str = Field(pattern=r'^[a-f0-9]{64}$')
    guard_result: bool | None = None  # Actual PlannerGuard result only.
    knowledge_guard_pass: bool | None = None
    error_code: StepIdentifier | None = None
    latency_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    token_usage: RAGTokenUsage | None = None
    provenance: Literal['static_retrieval', 'synthetic_test', 'external_evidence']

    @model_validator(mode='after')
    def consistent(self):
        if self.guard_result is not None and self.planner_selected_capabilities is None:
            raise ValueError('RAG_GUARD_REQUIRES_PLANNER_EVIDENCE')
        if self.knowledge_guard_pass is False and not self.error_code:
            raise ValueError('RAG_KNOWLEDGE_FAILURE_CODE_REQUIRED')
        return self


def _rate(numerator, denominator, *, eligible, missing):
    return {'numerator': numerator, 'denominator': denominator,
            'rate': numerator / denominator if denominator else None,
            'eligible': eligible, 'missing': missing}


def _percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * p
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def load_cases(path=None):
    path = Path(path) if path is not None else ROOT / 'evaluation' / 'capability_rag_cases.json'
    values = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(values, list):
        raise ValueError('RAG_CASES_MUST_BE_LIST')
    cases = [CapabilityRAGCase.model_validate(v) for v in values]
    if len({c.case_id for c in cases}) != len(cases):
        raise ValueError('RAG_DUPLICATE_CASE')
    return cases


class CapabilityRAGEvaluator:
    """Pure evidence consumer. No Runtime, Retriever, Parser or LLM calls."""
    def evaluate(self, cases, evidence, *, snapshot):
        cases = [CapabilityRAGCase.model_validate(c.model_dump()) for c in cases]
        ids = {c.case_id for c in cases}
        if len(ids) != len(cases):
            raise ValueError('RAG_DUPLICATE_CASE')
        rows = {}
        for raw in evidence:
            row = CapabilityRAGEvidence.model_validate(raw.model_dump())
            key = (row.source, row.case_id)
            if row.case_id not in ids or key in rows:
                raise ValueError('RAG_EVIDENCE_CASE_INVALID')
            if (row.registry_version != snapshot.registry_version
                    or row.manifest_hash != snapshot.manifest_hash):
                raise ValueError('RAG_EVIDENCE_REGISTRY_MISMATCH')
            rows[key] = row
        known = {spec.step_name for spec in snapshot.capabilities}
        report = {'total_cases': len(cases), 'case_results': [], 'comparison': {}}
        for source in ('BEFORE', 'AFTER'):
            retrieval_n = retrieval_d = retrieval_p = retrieval_count = 0
            plan_n = plan_d = plan_count = 0
            unknown_n = unknown_d = 0
            guard_n = guard_d = conflict_n = conflict_d = 0
            latencies, token_rows = [], []
            for case in cases:
                row = rows.get((source, case.case_id))
                if row is None:
                    continue
                expected = Counter(case.expected_capabilities)
                if row.retrieved_capabilities is not None:
                    predicted = Counter(row.retrieved_capabilities)
                    retrieval_n += sum((expected & predicted).values())
                    retrieval_d += sum(expected.values())
                    retrieval_p += sum(predicted.values())
                    retrieval_count += 1
                if row.planner_selected_capabilities is not None:
                    predicted = Counter(row.planner_selected_capabilities)
                    plan_n += sum((expected & predicted).values())
                    plan_d += sum((expected | predicted).values())
                    plan_count += 1
                    unknown_n += sum(v for name, v in predicted.items() if name not in known)
                    unknown_d += sum(predicted.values())
                if row.guard_result is not None:
                    guard_n += int(row.guard_result)
                    guard_d += 1
                if row.knowledge_guard_pass is not None:
                    conflict_n += int(not row.knowledge_guard_pass)
                    conflict_d += 1
                if row.latency_ms is not None:
                    latencies.append(row.latency_ms)
                if row.token_usage is not None:
                    token_rows.append(row.token_usage)
            total = len(cases)
            metrics = {
                'retrieval_recall_at_k': _rate(retrieval_n, retrieval_d,
                    eligible=retrieval_count, missing=total - retrieval_count),
                'retrieval_precision_at_k': _rate(retrieval_n, retrieval_p,
                    eligible=retrieval_count, missing=total - retrieval_count),
                # Micro multiset intersection/union; extras and omissions both penalized.
                'planner_capability_accuracy': _rate(plan_n, plan_d,
                    eligible=plan_count, missing=total - plan_count),
                'unknown_capability_rate': _rate(unknown_n, unknown_d,
                    eligible=plan_count, missing=total - plan_count),
                'knowledge_conflict_rate': _rate(conflict_n, conflict_d,
                    eligible=conflict_d, missing=total - conflict_d),
                'plan_valid_rate': _rate(guard_n, guard_d,
                    eligible=guard_d, missing=total - guard_d),
                'latency_ms': {'count': len(latencies), 'missing': total - len(latencies),
                    'mean': mean(latencies) if latencies else None,
                    'p50': _percentile(latencies, .5), 'p95': _percentile(latencies, .95)},
                'token_cost': None,
                'token_usage': {'eligible': len(token_rows), 'missing': total - len(token_rows),
                    'input_tokens': sum(t.input_tokens for t in token_rows) if token_rows else None,
                    'output_tokens': sum(t.output_tokens for t in token_rows) if token_rows else None},
            }
            report[source.lower()] = metrics
        for case in cases:
            report['case_results'].append({'case_id': case.case_id,
                'before': rows[('BEFORE', case.case_id)].model_dump(mode='json')
                    if ('BEFORE', case.case_id) in rows else None,
                'after': rows[('AFTER', case.case_id)].model_dump(mode='json')
                    if ('AFTER', case.case_id) in rows else None})
        paired = [(c, rows[('BEFORE', c.case_id)], rows[('AFTER', c.case_id)]) for c in cases
                  if ('BEFORE', c.case_id) in rows and ('AFTER', c.case_id) in rows]
        if any(b.knowledge_version != a.knowledge_version for _, b, a in paired):
            raise ValueError('RAG_COMPARISON_KNOWLEDGE_MISMATCH')
        # Paired aggregate only. Do not compare unpaired populations as improvement.
        paired_cases = [c for c, _, _ in paired]
        if len(paired_cases) != len(cases) and paired_cases:
            paired_report = self.evaluate(paired_cases, [r for _, b, a in paired for r in (b, a)],
                                          snapshot=snapshot)
        else:
            paired_report = report
        for key in ('retrieval_recall_at_k', 'retrieval_precision_at_k', 'planner_capability_accuracy'):
            before = paired_report['before'][key]['rate']
            after = paired_report['after'][key]['rate']
            report['comparison'][key + '_change'] = after - before if paired and before is not None and after is not None else None
        report['comparison']['paired_cases'] = len(paired)
        return report


def collect_retrieval_evidence(cases, retriever):
    """Explicit experiment collector, separate from evidence-only evaluation."""
    result = []
    snapshot = retriever.guard.snapshot
    for case in cases:
        for source in ('BEFORE', 'AFTER'):
            start = perf_counter()
            try:
                context = (retriever.all_context() if source == 'BEFORE'
                           else retriever.retrieve_context(case.task_description))
            except CapabilityKnowledgeError as exc:
                names, checked, code = None, False, exc.code
            else:
                names = [doc.capability_name for doc in context.capabilities]
                checked, code = True if names else None, None
            result.append(CapabilityRAGEvidence(case_id=case.case_id, source=source,
                retrieved_capabilities=names, registry_version=snapshot.registry_version,
                manifest_hash=snapshot.manifest_hash, knowledge_version=retriever.knowledge_version,
                knowledge_guard_pass=checked, error_code=code,
                latency_ms=(perf_counter() - start) * 1000, provenance='static_retrieval'))
    return result


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=Path)
    parser.add_argument('--evidence', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'evaluation/reports/capability_rag_result.json')
    parser.add_argument('--save-evidence', type=Path)
    args = parser.parse_args(argv)
    protected = {p.resolve() for p in (args.cases or ROOT / 'evaluation/capability_rag_cases.json', args.evidence) if p}
    outputs = [p.resolve() for p in (args.output, args.save_evidence) if p]
    if len(outputs) != len(set(outputs)) or protected & set(outputs):
        raise ValueError('RAG_REPORT_PATH_CONFLICT')
    from services.workflow_capability_definitions import build_default_registry, DEFAULT_SCHEMA_CATALOG
    snapshot = build_default_registry().freeze()
    cases = load_cases(args.cases)
    if args.evidence:
        evidence = [CapabilityRAGEvidence.model_validate(v)
                    for v in json.loads(args.evidence.read_text(encoding='utf-8'))]
    else:
        from services.capability_retriever import CapabilityRetriever
        evidence = collect_retrieval_evidence(cases,
            CapabilityRetriever(snapshot, schema_catalog=DEFAULT_SCHEMA_CATALOG))
    report = CapabilityRAGEvaluator().evaluate(cases, evidence, snapshot=snapshot)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    if args.save_evidence:
        args.save_evidence.parent.mkdir(parents=True, exist_ok=True)
        args.save_evidence.write_text(json.dumps([v.model_dump(mode='json') for v in evidence],
            ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'case_results'}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
