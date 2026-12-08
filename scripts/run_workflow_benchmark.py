"""Synthetic offline benchmark: execute once, then analyze saved evidence only.

Default DEMO mode never connects DB/Redis/MCP/LLM. Call run_cases with an
explicitly injected Runtime to evaluate other modes; no production auto-wiring.
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

from pydantic import ValidationError
from evaluation.workflow_evaluator import ExpectedIntent
from evaluation.workflow_quality_evaluator import WorkflowQualityEvaluator, BenchmarkObservation
from models.runtime_config import RuntimeConfig
from models.workflow_request import WorkflowRequest
from services.workflow_runtime_factory import WorkflowRuntimeFactory, WorkflowRuntimeError


async def run_cases(cases, runtime):
    observations = []
    for case in cases:
        evidence, response, status, code, stage = {}, None, 'failure', None, None
        try:
            request = WorkflowRequest(message=case.query,top_k=case.expected_constraints.top_k)
        except ValidationError:
            code,stage = 'WORKFLOW_REQUEST_INVALID','REQUEST'
        else:
            try:
                response,evidence = await runtime.execute_with_evidence(request)
                status = 'success'
            except WorkflowRuntimeError as exc:
                status = 'clarification' if exc.code == 'WORKFLOW_NEEDS_CLARIFICATION' else 'failure'
                code,stage,evidence = exc.code,exc.stage,exc.evidence or {}
        value = evidence.get('intent')
        # Safe projection; no raw query, Prompt, Memory, copy text or LLM output
        # survives into the report. Response remains request-local evidence only.
        intent = ExpectedIntent.model_validate({k:v for k,v in value.items()
            if k in ExpectedIntent.model_fields}) if isinstance(value,dict) else None
        observations.append(BenchmarkObservation(case_id=case.case_id,status=status,intent=intent,
            plan_steps=[] if stage == 'REQUEST' else evidence.get('plan_steps'), stages=evidence.get('stages', {}),
            response_payload=response.model_dump() if response is not None else None,
            error_code=code,stage=stage))
    return observations


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--cases',type=Path,default=ROOT/'evaluation/workflow_benchmark_cases.json')
    parser.add_argument('--output',type=Path,default=ROOT/'evaluation/stage91_results.json')
    args = parser.parse_args(argv)
    evaluator = WorkflowQualityEvaluator()
    cases = evaluator.load_cases(args.cases)
    start = perf_counter()
    runtime = WorkflowRuntimeFactory().create(RuntimeConfig(mode='DEMO'))
    observations = asyncio.run(run_cases(cases,runtime))
    report = evaluator.evaluate(cases,observations)
    payload = report.model_dump(mode='json')
    payload.update(evidence_boundary='DEMO_json_catalog_fake_inventory_fake_marketing_no_live_services',
                   elapsed_ms=(perf_counter()-start)*1000, dataset=str(args.cases.name))
    args.output.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in payload.items() if k != 'results'},ensure_ascii=False,indent=2))
    return 0 if report.passed_cases == report.total_cases and report.total_cases else 1


if __name__ == '__main__': raise SystemExit(main())
