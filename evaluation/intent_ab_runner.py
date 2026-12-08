"""Offline evidence collection, separate from pure scoring. No real LLM factory."""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from time import perf_counter

from pydantic import ValidationError

from evaluation.intent_ab_evaluator import IntentABEvaluator, IntentCase, IntentEvaluationEvidence, IntentSnapshot
from models.query_intent_schema import NaturalLanguageRequest

# Exact labels on STRUCTURED outputs only. Never scan or parse a query here.
LABELS = {'手机': 'phone', '笔记本': 'laptop', '平板': 'tablet', '耳机': 'headphone',
    '显示器': 'monitor', '存储': 'storage', '配件': 'accessory', '穿戴': 'wearable',
    '无人机': 'drone', '游戏机': 'console', '拍照': 'camera', '续航': 'battery',
    '轻薄': 'lightweight', '学生': 'student', '学习': 'learning', '办公': 'office',
    '游戏': 'gaming', '旅行': 'travel', '华为': 'Huawei', '小米': 'Xiaomi', '三星': 'Samsung'}
SAFE_LABELS = set(LABELS.values()) | {'Apple', 'Sony', 'OPPO', 'vivo', 'Anker', 'Dell'}


def _label(term):
    if term in LABELS:
        return LABELS[term]
    if term in SAFE_LABELS:
        return term
    # Preserve unknown facts as distinguishable opaque IDs, not raw user text.
    return 'unknown_' + hashlib.sha256(term.encode('utf-8')).hexdigest()[:24]


def project_intent(intent, metadata=None):
    """Lossless hard/soft separation; no guessing soft signals for Rule outputs."""
    values = dict(categories=[_label(c) for c in intent.categories],
        price_min=intent.price_min, price_max=intent.price_max,
        brands=[_label(v) for v in intent.brands], excluded_brands=[_label(v) for v in intent.excluded_brands],
        hard_features=[_label(v) for v in intent.positive_features],
        negative_features=[_label(v) for v in intent.negative_features],
        occasion=[_label(v) for v in metadata.occasion] if metadata else ([_label(intent.occasion)] if intent.occasion else []))
    if metadata is not None:
        values['soft_preferences'] = [_label(v) for v in metadata.soft_preferences]
    return IntentSnapshot(**values)


def load_cases(path):
    rows = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(rows, list):
        raise ValueError('CASE_DATASET_MUST_BE_ARRAY')
    cases = [IntentCase.model_validate(row) for row in rows]
    if len({c.case_id for c in cases}) != len(cases):
        raise ValueError('DUPLICATE_CASE_ID')
    return cases


def serialize_evidence(row):
    # Stage flags/token_usage are explicit null when unavailable. Within Intent,
    # an unexported field stays absent, distinct from an observed null/empty value.
    value = row.model_dump()
    if row.intent is not None:
        value['intent'] = row.intent.model_dump(exclude_unset=True)
    return value


async def collect_evidence(cases, *, parser=None, llm_agent=None, guard=None):
    """Collector may execute injected paths ONCE; Evaluator never does.

    No LLM dependency means no LLM row, not a fabricated failure or Fake answer.
    Injected LLM is always marked synthetic_test; recorded real evidence must be
    supplied separately. No provider, key lookup, Planner or business dependency.
    """
    if parser is None:
        from services.query_parser import QueryParser
        parser = QueryParser()
    if llm_agent is not None and guard is None:
        raise ValueError('INTENT_GUARD_REQUIRED')
    rows = []
    for case in cases:
        start = perf_counter()
        try:
            request = NaturalLanguageRequest(message=case.query)
        except ValidationError:
            rows.append(IntentEvaluationEvidence(case_id=case.case_id, source='RULE',
                provenance='rule_execution', decision='rejected', executable_intent=False,
                error_code='QUERY_INPUT_INVALID', latency_ms=(perf_counter()-start)*1000))
            if llm_agent is not None:
                rows.append(IntentEvaluationEvidence(case_id=case.case_id, source='LLM',
                    provenance='synthetic_test', proposal_available=False, decision='rejected',
                    executable_intent=False, error_code='QUERY_INPUT_INVALID', latency_ms=None))
            continue
        value = parser.parse(request.message)
        clarified = value.needs_clarification
        rows.append(IntentEvaluationEvidence(case_id=case.case_id, source='RULE', provenance='rule_execution',
            intent=project_intent(value), needs_clarification=clarified, executable_intent=not clarified,
            decision='clarification' if clarified else 'execute',
            latency_ms=(perf_counter()-start)*1000, error_code='QUERY_NEEDS_CLARIFICATION' if clarified else None))
        if llm_agent is None:
            continue
        from agents.llm_intent_agent import LLMIntentError
        start = perf_counter()
        try:
            result = await llm_agent.run(request=request, case_id=case.case_id)
        except LLMIntentError as exc:
            observation = exc.observation
            rows.append(IntentEvaluationEvidence(case_id=case.case_id, source='LLM', provenance='synthetic_test',
                proposal_available=False, json_valid=observation.json_valid, schema_valid=observation.schema_valid,
                decision='failure', executable_intent=False, error_code=exc.code, latency_ms=(perf_counter()-start)*1000))
            continue
        observation = result.data['observation']
        if not result.success:
            rows.append(IntentEvaluationEvidence(case_id=case.case_id, source='LLM', provenance='synthetic_test',
                proposal_available=False, json_valid=observation.json_valid, schema_valid=observation.schema_valid,
                decision='failure', executable_intent=False, error_code=result.error_code, latency_ms=(perf_counter()-start)*1000))
            continue
        checked = guard.validate(result.data['proposal'], request, case_id=case.case_id)
        rows.append(IntentEvaluationEvidence(case_id=case.case_id, source='LLM', provenance='synthetic_test',
            proposal_available=True, json_valid=observation.json_valid, schema_valid=observation.schema_valid,
            guard_pass=checked.success, intent=project_intent(checked.validated_intent, checked.metadata) if checked.success else None,
            needs_clarification=checked.needs_clarification,
            executable_intent=checked.success, error_code=checked.error_code,
            decision='execute' if checked.success else 'clarification' if checked.needs_clarification else 'rejected',
            latency_ms=(perf_counter()-start)*1000))
    return rows


def main(argv=None):
    root = Path(__file__).resolve().parent
    cli = argparse.ArgumentParser(description='Offline Intent AB: Rule collection or evidence-only re-scoring; never real LLM.')
    cli.add_argument('--cases', type=Path, default=root / 'intent_cases.json')
    cli.add_argument('--evidence', type=Path, help='Existing safe evidence; no execution when supplied')
    cli.add_argument('--output', type=Path, default=root / 'reports' / 'intent_ab_result.json')
    cli.add_argument('--save-evidence', type=Path)
    args = cli.parse_args(argv)
    protected = {args.cases.resolve()}
    if args.evidence:
        protected.add(args.evidence.resolve())
    if (args.output.resolve() in protected or args.save_evidence and (
            args.save_evidence.resolve() in protected or args.save_evidence.resolve() == args.output.resolve())):
        raise ValueError('EVALUATION_OUTPUT_CONFLICT')
    cases = load_cases(args.cases)
    if args.evidence:
        rows = [IntentEvaluationEvidence.model_validate(row) for row in json.loads(args.evidence.read_text(encoding='utf-8'))]
    else:
        rows = asyncio.run(collect_evidence(cases))
    report = IntentABEvaluator().evaluate(cases, rows)
    report['overall']['dataset_sha256'] = hashlib.sha256(args.cases.read_bytes()).hexdigest()
    report['overall']['collection_mode'] = 'evidence_only' if args.evidence else 'rule_only_no_llm'
    report['overall']['projection_version'] = 'intent_ab_v1'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    if args.save_evidence:
        args.save_evidence.parent.mkdir(parents=True, exist_ok=True)
        args.save_evidence.write_text(json.dumps([serialize_evidence(row) for row in rows],
            ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({'total_cases': len(cases), 'evidence': len(rows),
                      'rule_accuracy': report['rule']['accuracy'], 'llm_accuracy': report['llm']['accuracy'],
                      'paired_cases': report['comparison']['paired_cases']}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
