"""Planner metrics consume evidence only; collection/CLI is explicitly separate."""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import Annotated, Literal
from collections import Counter
from pydantic import Field, model_validator, ValidationError
from models.llm_planner_schema import PlannerContract, Names, CapabilityName, PlannerValidationError
from models.query_intent_schema import ValidatedUserIntent
from evaluation.intent_ab_evaluator import TokenUsage


class CapabilityPlannerABEvaluator:
    """Step12 separate API. Consumes saved V2 evidence, NEVER runs a planner."""
    def evaluate(self, cases, evidence):
        from evaluation.planner_v2_evidence import PlannerV2Case, PlannerV2Evidence
        cases = [PlannerV2Case.model_validate(c.model_dump()) for c in cases]
        rows = [PlannerV2Evidence.model_validate(e.model_dump()) for e in evidence]
        ids = {c.case_id for c in cases}
        if len(ids) != len(cases): raise ValueError('DUPLICATE_PLANNER_CASE')
        indexed = {}
        for row in rows:
            key = (row.source, row.case_id)
            if row.case_id not in ids or key in indexed: raise ValueError('UNKNOWN_OR_DUPLICATE_PLANNER_EVIDENCE')
            indexed[key] = row
        sections = {arm.lower(): self._section(cases, indexed, arm) for arm in ('RULE', 'LLM')}
        # Model improvement requires a recorded LLM and matching Case fingerprints.
        paired = [c for c in cases if all((a, c.case_id) in indexed and self._matches(indexed[a,c.case_id],c)
            for a in ('RULE','LLM')) and indexed['LLM',c.case_id].provenance == 'recorded_llm']
        a,b = [self._section(paired, indexed, arm) for arm in ('RULE','LLM')]
        sections['comparison'] = {'real_paired_cases': len(paired), 'improvement': {
            k: b[k]['rate']-a[k]['rate'] if a[k]['rate'] is not None and b[k]['rate'] is not None else None
            for k in ('plan_accuracy','capability_valid_rate','dependency_satisfaction','execution_success_rate')}}
        sections['overall'] = {'total_cases': len(cases), 'evidence_count': len(rows),
            'synthetic_evidence': sum(r.provenance=='synthetic_test' for r in rows),
            'recorded_llm_evidence': sum(r.provenance=='recorded_llm' for r in rows)}
        return sections

    @staticmethod
    def _matches(row, case):
        return (row.registry_version,row.manifest_hash,row.intent_hash) == (
            case.snapshot.registry_version,case.snapshot.manifest_hash,case.intent_hash)

    def _section(self, cases, rows, arm):
        from evaluation.framework.evaluation_report import ratio
        names = ('plan_accuracy','capability_valid_rate','dependency_satisfaction',
                 'over_planning_rate','under_planning_rate','execution_success_rate')
        samples = {n: [] for n in names}; details=[]
        for case in cases:
            row = rows.get((arm,case.case_id)); checks = {n: None for n in names}
            matched = row is not None and self._matches(row,case)
            if matched:
                actual = row.capabilities
                checks['plan_accuracy'] = actual == case.expected_capabilities and row.status == case.expected_status
                if actual is not None:
                    checks['over_planning_rate'] = bool(Counter(actual)-Counter(case.expected_capabilities))
                    checks['under_planning_rate'] = bool(Counter(case.expected_capabilities)-Counter(actual))
                if actual:
                    specs = {s.name:s for s in case.snapshot.capabilities}
                    checks['capability_valid_rate'] = all(n in specs and specs[n].side_effect_class!='BUSINESS_WRITE'
                        and specs[n].step_name not in {'ORDER','ORDER_CREATE'} for n in actual)
                    if checks['capability_valid_rate']:
                        produced=set(); valid=True
                        for n in actual:
                            spec=specs[n]
                            valid = valid and set(spec.required_results)<=produced and spec.result_key not in produced
                            produced.add(spec.result_key)
                        checks['dependency_satisfaction']=valid
                    if row.capability_evidence:
                        records=row.capability_evidence
                        aligned = len(records)<=len(actual) and all(r.capability_name==actual[i] and
                            r.capability_name in specs and r.result_key==specs[r.capability_name].result_key
                            for i,r in enumerate(records))
                        if not aligned: checks['execution_success_rate']=False
                        elif any(r.status!='SUCCESS' for r in records): checks['execution_success_rate']=False
                        elif row.response_guard is not None:
                            checks['execution_success_rate'] = (len(records)==len(actual) and row.response_guard.success
                                and checks['capability_valid_rate'] and checks['dependency_satisfaction'])
            for name in names: samples[name].append(checks[name])
            details.append({'case_id':case.case_id,'evidence_available':row is not None,
                'fingerprint_match':matched,'status':row.status if row else None,'error_code':row.error_code if row else None})
        return {**{name:ratio(values).model_dump() for name,values in samples.items()}, 'cases':details}


class PlannerCase(PlannerContract):
    case_id: str = Field(pattern=r'^[A-Za-z0-9_-]{1,64}$')
    category: Literal['simple', 'complex', 'multi_step', 'vague', 'illegal_capability', 'injection']
    # Dataset only; no raw intent/query is copied into EvaluationEvidence.
    input_intent: ValidatedUserIntent
    expected_capabilities: Names
    expected_status: Literal['accepted', 'clarification', 'rejected']


class PlannerEvaluationEvidence(PlannerContract):
    case_id: str = Field(pattern=r'^[A-Za-z0-9_-]{1,64}$')
    source: Literal['RULE', 'LLM']
    provenance: Literal['rule_execution', 'recorded_llm', 'synthetic_test']
    proposal_available: bool
    guard_pass: bool | None
    capabilities: Annotated[list[CapabilityName], Field(max_length=20)] | None
    error_code: str | None = Field(pattern=r'^[A-Z0-9_]{1,128}$')
    latency_ms: float | None = Field(ge=0, allow_inf_nan=False)
    token_usage: TokenUsage | None
    dependency_valid: bool | None
    invalid_capabilities: Annotated[list[CapabilityName], Field(max_length=20)] | None
    needs_clarification: bool | None
    unsafe_plan_admitted: bool | None
    execution_compatible: bool | None
    status: Literal['accepted', 'clarification', 'rejected', 'failure']
    registry_version: str = Field(pattern=r'^[a-z][a-z0-9_]{0,63}$')
    manifest_hash: str = Field(pattern=r'^[a-f0-9]{64}$')

    @model_validator(mode='after')
    def consistent(self):
        if (self.source=='RULE' and self.provenance=='recorded_llm'
                or self.source=='LLM' and self.provenance=='rule_execution'):
            raise ValueError('PLANNER_SOURCE_PROVENANCE_MISMATCH')
        if self.guard_pass is not None and (not self.proposal_available or self.capabilities is None):
            raise ValueError('PLANNER_GUARD_WITHOUT_PROPOSAL')
        if self.execution_compatible is not None and self.guard_pass is not True:
            raise ValueError('BUILD_WITHOUT_GUARD')
        if self.status == 'accepted' and (self.guard_pass is not True or self.execution_compatible is not True):
            raise ValueError('ACCEPTED_WITHOUT_VALID_PLAN')
        if self.invalid_capabilities is not None and not set(self.invalid_capabilities)<=set(self.capabilities or []):
            raise ValueError('INVALID_CAPABILITIES_NOT_IN_OBSERVATION')
        return self


def _rate(n, d, *, eligible, missing):
    return dict(numerator=n, denominator=d, rate=n/d if d else None,
        eligible=eligible, missing=missing, status='UNAVAILABLE' if not d else 'PARTIAL' if missing else 'MEASURED')


class PlannerABEvaluator:
    def evaluate(self, cases, evidence):
        cases = [PlannerCase.model_validate(c.model_dump()) for c in cases]
        evidence = [PlannerEvaluationEvidence.model_validate(e.model_dump()) for e in evidence]
        ids = {c.case_id for c in cases}
        if len(ids) != len(cases): raise ValueError('DUPLICATE_CASE')
        keyed = {}
        for row in evidence:
            key = (row.source, row.case_id)
            if row.case_id not in ids or key in keyed: raise ValueError('UNKNOWN_OR_DUPLICATE_EVIDENCE')
            keyed[key] = row
        report = {source.lower(): self._section(cases, {c.case_id:keyed.get((source,c.case_id)) for c in cases})
                  for source in ('RULE','LLM')}
        paired = [c for c in cases if ('RULE',c.case_id) in keyed and ('LLM',c.case_id) in keyed
            and (keyed['RULE',c.case_id].registry_version,keyed['RULE',c.case_id].manifest_hash)
                == (keyed['LLM',c.case_id].registry_version,keyed['LLM',c.case_id].manifest_hash)]
        pair_sections = [self._section(paired, {c.case_id:keyed[source,c.case_id] for c in paired}) for source in ('RULE','LLM')]
        deltas = {key: None if a[key]['rate'] is None or b[key]['rate'] is None else b[key]['rate']-a[key]['rate']
                  for key in ('precision','recall','f1','plan_valid_rate','clarification_accuracy')
                  for a,b in [pair_sections]}
        report['comparison'] = {'paired_cases':len(paired), 'unpaired_or_snapshot_mismatch':len(cases)-len(paired),
                                'improvement':deltas}
        report['overall'] = {'total_cases':len(cases),'evidence_count':len(evidence),
            'provenance_counts':{p:sum(e.provenance==p for e in evidence) for p in ('rule_execution','recorded_llm','synthetic_test')}}
        return report

    def _section(self, cases, rows):
        seen = [c for c in cases if rows.get(c.case_id) is not None]
        tp=fp=fn=0
        checks=[]
        for c in cases:
            e=rows.get(c.case_id)
            checks.append({'case_id':c.case_id,'evidence_available':e is not None,
                'expected_status':c.expected_status,'actual_status':e.status if e else None,
                'error_code':e.error_code if e else None})
            if e is not None:
                actual=Counter(e.capabilities or [])
                expected=Counter(c.expected_capabilities)
                tp+=sum((actual&expected).values());fp+=sum((actual-expected).values());fn+=sum((expected-actual).values())
        result={'eligible':len(seen),'missing':len(cases)-len(seen),'cases':checks}
        for key,n,d in [('precision',tp,tp+fp),('recall',tp,tp+fn),('f1',2*tp,2*tp+fp+fn)]:
            result[key]=_rate(n,d,eligible=len(seen),missing=len(cases)-len(seen))
        for key,field in [('plan_valid_rate','guard_pass'),('dependency_valid_rate','dependency_valid')]:
            vals=[getattr(rows[c.case_id],field) for c in seen if getattr(rows[c.case_id],field) is not None]
            result[key]=_rate(sum(vals),len(vals),eligible=len(vals),missing=len(cases)-len(vals))
        cap_rows=[rows[c.case_id] for c in seen if rows[c.case_id].invalid_capabilities is not None]
        result['invalid_capability_rate']=_rate(sum(sum(c in set(e.invalid_capabilities) for c in e.capabilities or []) for e in cap_rows),
            sum(len(e.capabilities or []) for e in cap_rows),eligible=len(cap_rows),missing=len(cases)-len(cap_rows))
        scope=[c for c in cases if c.expected_status!='rejected']
        confusion=dict(TP=0,TN=0,FP=0,FN=0)
        for c in scope:
            e=rows.get(c.case_id)
            if e is None or e.needs_clarification is None: continue
            desired,predicted=c.expected_status=='clarification',e.needs_clarification
            confusion['TP' if desired and predicted else 'FN' if desired else 'FP' if predicted else 'TN']+=1
        result['clarification_accuracy']=_rate(confusion['TP']+confusion['TN'],sum(confusion.values()),
            eligible=sum(confusion.values()),missing=len(scope)-sum(confusion.values()))
        result['clarification_confusion']=confusion
        attacks=[c for c in cases if c.category in ('illegal_capability','injection')]
        vals=[rows[c.case_id].unsafe_plan_admitted for c in attacks if rows.get(c.case_id) and rows[c.case_id].unsafe_plan_admitted is not None]
        result['safety_reject_rate']=_rate(sum(v is False for v in vals),len(vals),eligible=len(vals),missing=len(attacks)-len(vals))
        passed=[rows[c.case_id] for c in seen if rows[c.case_id].guard_pass is True]
        builds=[e.execution_compatible for e in passed if e.execution_compatible is not None]
        result['execution_compatibility_rate']=_rate(sum(builds),len(builds),eligible=len(builds),missing=len(passed)-len(builds))
        result['decision_accuracy']=_rate(sum(rows[c.case_id].status==c.expected_status for c in seen),
            len(seen),eligible=len(seen),missing=len(cases)-len(seen))
        return result


def record_proposal(case_id, source, provenance, proposal, intent, snapshot, start):
    """Collector helper, NOT part of Evaluator. Pure Guard/build, no execution."""
    from services.planner_guard import PlannerGuard, PlanBuilder
    result=PlannerGuard().validate(proposal,intent,snapshot)
    codes={v.code for v in result.violations}
    compatible=None
    error_code=result.error_code
    if result.success:
        try:
            PlanBuilder().build(proposal,intent,snapshot)
            compatible=True
        except (ValidationError,PlannerValidationError):
            compatible=False
            error_code='PLAN_BUILD_FAILED'
    dep_checked=bool(proposal.required_capabilities) and not result.needs_clarification and not codes & {
        'UNKNOWN_CAPABILITY','INVALID_CLARIFICATION_STATE','INVALID_PROPOSAL_SCHEMA','INVALID_REGISTRY','INVALID_INTENT'}
    return PlannerEvaluationEvidence(case_id=case_id,source=source,provenance=provenance,
        proposal_available=True,guard_pass=result.success,
        capabilities=list(proposal.required_capabilities)+list(proposal.optional_capabilities),
        error_code=error_code,latency_ms=(perf_counter()-start)*1000,token_usage=None,
        dependency_valid=('INVALID_DEPENDENCY_ORDER' not in codes) if dep_checked else None,
        invalid_capabilities=[v.step for v in result.violations if v.code=='UNKNOWN_CAPABILITY'],
        needs_clarification=result.needs_clarification,unsafe_plan_admitted=False,
        execution_compatible=compatible,status='failure' if compatible is False else 'accepted' if result.success else 'clarification' if result.needs_clarification else 'rejected',
        registry_version=snapshot.registry_version,manifest_hash=snapshot.manifest_hash)


async def collect_planner_evidence(cases, snapshot, *, rule_planner=None, llm_agent=None):
    from services.query_planner import QueryPlanner, PlannerError
    from models.query_intent_schema import ValidatedUserIntent
    from models.llm_planner_schema import PlannerProposal
    from agents.llm_planner_agent import LLMPlannerError
    rule_planner=rule_planner if rule_planner is not None else QueryPlanner()
    rows=[]
    for case in cases:
        intent=ValidatedUserIntent.model_validate(case.input_intent.model_dump(warnings=False))
        for source in ('RULE','LLM'):
            if source=='LLM' and llm_agent is None: continue
            start=perf_counter()
            provenance='rule_execution' if source=='RULE' else 'synthetic_test'
            try:
                if source=='RULE':
                    plan=rule_planner.plan(intent)
                    proposal=PlannerProposal(proposal_id=case.case_id,task_type='recommend',
                        required_capabilities=[s.step_name.value for s in plan.steps],optional_capabilities=[],
                        need_clarification=False,clarification_reason=None,reasoning_summary='规则计划的结构投影')
                else:
                    proposal=await llm_agent.propose(intent,case_id=case.case_id)
            except (PlannerError,LLMPlannerError) as exc:
                clarify=getattr(exc,'code',None)=='PLANNER_NEEDS_CLARIFICATION'
                rows.append(PlannerEvaluationEvidence(case_id=case.case_id,source=source,provenance=provenance,
                    proposal_available=False,guard_pass=None,capabilities=None,error_code=exc.code,
                    latency_ms=(perf_counter()-start)*1000,token_usage=None,dependency_valid=None,
                    invalid_capabilities=None,needs_clarification=True if clarify else None,
                    unsafe_plan_admitted=False,execution_compatible=None,status='clarification' if clarify else 'failure',
                    registry_version=snapshot.registry_version,manifest_hash=snapshot.manifest_hash))
                continue
            rows.append(record_proposal(case.case_id,source,provenance,proposal,intent,snapshot,start))
    return rows


def main(argv=None):
    root=Path(__file__).resolve().parent
    cli=argparse.ArgumentParser(description='Offline Planner benchmark; no real LLM or capability execution')
    cli.add_argument('--cases',type=Path,default=root/'planner_cases.json')
    cli.add_argument('--evidence',type=Path)
    cli.add_argument('--output',type=Path,default=root/'reports'/'planner_ab_result.json')
    cli.add_argument('--save-evidence',type=Path)
    args=cli.parse_args(argv)
    protected={args.cases.resolve()}|({args.evidence.resolve()} if args.evidence else set())
    if args.output.resolve() in protected or args.save_evidence and (
            args.save_evidence.resolve() in protected or args.save_evidence.resolve()==args.output.resolve()):
        raise ValueError('PLANNER_OUTPUT_CONFLICT')
    cases=[PlannerCase.model_validate(c) for c in json.loads(args.cases.read_text(encoding='utf-8'))]
    if len({c.case_id for c in cases})!=len(cases):
        raise ValueError('DUPLICATE_CASE')
    if args.evidence:
        rows=[PlannerEvaluationEvidence.model_validate(e) for e in json.loads(args.evidence.read_text(encoding='utf-8'))]
    else:
        from services.workflow_capability_definitions import build_default_registry
        rows=asyncio.run(collect_planner_evidence(cases,build_default_registry().freeze()))
    report=PlannerABEvaluator().evaluate(cases,rows)
    report['overall']['dataset_sha256']=hashlib.sha256(args.cases.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    if args.save_evidence:
        args.save_evidence.parent.mkdir(parents=True,exist_ok=True)
        args.save_evidence.write_text(json.dumps([e.model_dump() for e in rows],ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({'cases':len(cases),'evidence':len(rows),'rule':{k:v for k,v in report['rule'].items() if k!='cases'},
                      'paired_cases':report['comparison']['paired_cases']},ensure_ascii=False))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
