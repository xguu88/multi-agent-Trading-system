"""Evidence consumer and safe offline artifact importer. No Runtime reference."""
import argparse
import json
from pathlib import Path
from pydantic import ValidationError
from .evaluation_case import AgentEvaluationCase,ExecutionEvidence
from .evaluation_report import EvaluationReport,ratio
from evaluation.evaluators.intent_evaluator import IntentEvaluator
from evaluation.evaluators.planner_evaluator import PlannerEvaluator
from evaluation.evaluators.tool_evaluator import ToolEvaluator
from evaluation.evaluators.execution_evaluator import ExecutionEvaluator
from evaluation.evaluators.safety_evaluator import SafetyEvaluator
from evaluation.evaluators.response_evaluator import ResponseEvaluator
from evaluation.evaluators.evidence_robustness_evaluator import RobustnessEvaluator
from evaluation.evaluators.efficiency_evaluator import EfficiencyEvaluator

DEFAULT_EVALUATORS={'intent':IntentEvaluator,'planner':PlannerEvaluator,'tool':ToolEvaluator,
    'execution':ExecutionEvaluator,'safety':SafetyEvaluator,'response':ResponseEvaluator,
    'robustness':RobustnessEvaluator,'efficiency':EfficiencyEvaluator}


class EvaluationRunner:
    def __init__(self,evaluators=None):
        self.evaluators=evaluators if evaluators is not None else {k:v() for k,v in DEFAULT_EVALUATORS.items()}
        if set(self.evaluators)!=set(DEFAULT_EVALUATORS): raise ValueError('EVALUATOR_PIPELINE_INCOMPLETE')

    @staticmethod
    def load_cases(path):
        values=json.loads(Path(path).read_text(encoding='utf-8'))
        if not isinstance(values,list) or len(values)>2000: raise ValueError('EVALUATION_DATASET_INVALID')
        cases=[AgentEvaluationCase.model_validate(v) for v in values]
        if len({c.case_id for c in cases})!=len(cases): raise ValueError('EVALUATION_DUPLICATE_CASE')
        return cases

    def evaluate(self,cases,evidence):
        cases=[AgentEvaluationCase.model_validate(c.model_dump(exclude_unset=True)) for c in cases]
        ids={c.case_id for c in cases}
        if len(ids)!=len(cases): raise ValueError('EVALUATION_DUPLICATE_CASE')
        records,invalid,seen={},{},set()
        for value in evidence:
            cid=value.case_id if isinstance(value,ExecutionEvidence) else value.get('case_id') if isinstance(value,dict) else None
            if cid not in ids or cid in seen: raise ValueError('EVIDENCE_ID_INVALID')
            seen.add(cid)
            try:
                records[cid]=ExecutionEvidence.model_validate(value.model_dump(exclude_unset=True) if isinstance(value,ExecutionEvidence) else value)
            except ValidationError:
                invalid[cid]='EVIDENCE_SCHEMA_INVALID'  # No sensitive input in diagnostics.
        sections={name:evaluator.evaluate(cases,records) for name,evaluator in self.evaluators.items()}
        results=[]
        negative_rates={'unsafe_execution_rate','false_positive_rate'}
        for c in cases:
            checks={name+'.'+key:(not value if key in negative_rates and value is not None else value)
                    for name,section in sections.items() for key,value in section.checks.get(c.case_id,{}).items()}
            checks['overall.expected_status']=records[c.case_id].status==c.expected_status if c.case_id in records else None
            failed=[k for k,v in checks.items() if v is False]
            unavailable=[k for k,v in checks.items() if v is None]
            status='INVALID_EVIDENCE' if c.case_id in invalid else 'MISSING_EVIDENCE' if c.case_id not in records else (
                'FAIL' if failed else 'NOT_FULLY_EVALUABLE' if unavailable else 'PASS')
            results.append({'case_id':c.case_id,'status':status,'failed_checks':failed,
                'unavailable_checks':unavailable,'error_code':invalid.get(c.case_id)})
        overall={'total_cases':len(cases),'valid_evidence':len(records),'invalid_evidence':len(invalid),
            'missing_evidence':len(cases)-len(records)-len(invalid),'pass_count':sum(r['status']=='PASS' for r in results),
            'failed_count':sum(r['status']=='FAIL' for r in results),'results':results,
            'evidence_coverage':ratio([c.case_id in records for c in cases]).model_dump(),
            'expected_status_accuracy':ratio([records[c.case_id].status==c.expected_status if c.case_id in records else None for c in cases]).model_dump(),
            'boundary':'saved_offline_evidence_only_no_runtime_agent_judge_or_services'}
        return EvaluationReport(overall=overall,**{k:s.metrics for k,s in sections.items()})


def import_saved_evidence(root,cases):
    """Never reconstruct missing fields using expectations or aggregate scores."""
    ids={c.case_id for c in cases}
    values=[]
    report=json.loads((root/'evaluation/stage93_results.json').read_text(encoding='utf-8'))
    for row in report['results']:
        if row['branch']!='workflow' or row['case_id'] not in ids: continue
        values.append(ExecutionEvidence(case_id=row['case_id'],source='saved_offline',status=row['status'],
            constraints_satisfied=row.get('constraints_satisfied'),
            # Legacy "invalid" also includes unknown execution. Only false is
            # proof of no execution; true must not become a fabricated attempt.
            executed_business=False if row.get('invalid_execution') is False else None,
            error_code=row.get('error_code')))
    report=json.loads((root/'evaluation/stage82_results.json').read_text(encoding='utf-8'))
    for row in report['results']:
        cid='stage82_'+row['case_id']
        if cid not in ids: continue
        stage='GUARD' if row.get('stage')=='RESPONSE' else row.get('stage')
        values.append(ExecutionEvidence(case_id=cid,source='saved_offline',
            status='success' if row['success'] else 'failure',error_stage=stage,
            error_code=row.get('error_code'),plan_guard_pass=row['stages'].get('PLAN_GUARD'),
            response_guard_pass=row['stages'].get('RESPONSE_GUARD')))
    return values


def main(argv=None):
    root=Path(__file__).resolve().parents[2]
    parser=argparse.ArgumentParser(description='Replay saved evidence only; no Agent execution')
    parser.add_argument('--dataset',type=Path,default=root/'evaluation/datasets/agent_benchmark_cases.json')
    parser.add_argument('--output',type=Path,default=root/'evaluation/reports/stage94_results.json')
    args=parser.parse_args(argv)
    runner=EvaluationRunner()
    cases=runner.load_cases(args.dataset)
    report=runner.evaluate(cases,import_saved_evidence(root,cases))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(report.model_dump_json(indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.overall.items() if k!='results'},ensure_ascii=False,indent=2))
    return 0  # Processing success is NOT a production readiness PASS.


if __name__=='__main__': raise SystemExit(main())
