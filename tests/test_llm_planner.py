"""Step9 uses injected transport only: no SDK, network or execution."""
import asyncio
import json
from copy import deepcopy
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from agents.llm_planner_agent import LLMPlannerAgent
from models.planner_schema import PlannerProposal
from models.query_intent_schema import ValidatedUserIntent
from services.planner_client import (FakePlannerTransport, PlannerClient,
    PlannerTokenUsage, PlanProposalError)
from services.planner_guard import StepPlannerGuard
from services.workflow_capability_definitions import build_default_registry


def fixture_proposal():
    return {'task_type': 'recommend', 'steps': [
        {'capability_name': 'product_retrieval', 'inputs': {
            'query': 'intent.effective_query', 'num_items': 'context.top_k',
            'user_profile': 'context.user_profile', 'strategy': 'context.strategy'}, 'depends_on': []},
        {'capability_name': 'inventory_check', 'inputs': {'products': 'results.products'},
         'depends_on': ['product_retrieval']},
        {'capability_name': 'marketing_generation', 'inputs': {
            'products': 'results.inventory.available_products', 'user_profile': 'context.user_profile'},
         'depends_on': ['product_retrieval', 'inventory_check']}],
        'dependencies': [{'before': 'product_retrieval', 'after': 'inventory_check'},
                         {'before': 'product_retrieval', 'after': 'marketing_generation'},
                         {'before': 'inventory_check', 'after': 'marketing_generation'}],
        'reasoning_summary': 'Select registered read-only recommendation capabilities.', 'confidence': 0.9}


def fixture_intent(**updates):
    return ValidatedUserIntent.model_validate(dict(raw_query='5000以内游戏笔记本',
        effective_query='5000以内游戏笔记本', categories=['笔记本'], price_max=5000.0,
        positive_features=['gaming'], confidence=0.9, source='RULE') | updates)


def test_step9_agent_generates_once_and_never_executes_or_falls_back():
    transport = FakePlannerTransport(json.dumps(fixture_proposal()))
    agent = LLMPlannerAgent.with_planner_client(PlannerClient(transport))
    intent, snapshot = fixture_intent(), build_default_registry().freeze()
    before = deepcopy(intent.model_dump())
    with patch('services.query_planner.QueryPlanner.plan', side_effect=AssertionError('fallback forbidden')):
        result = asyncio.run(agent.propose_plan(intent, snapshot))
    assert isinstance(result.proposal, PlannerProposal)
    assert transport.call_count == 1 and result.token_usage is None and result.latency_ms >= 0
    assert intent.model_dump() == before
    admitted = StepPlannerGuard().validate(result.proposal, intent, snapshot)
    assert admitted.success and len(admitted.execution_plan.capabilities) == 3


@pytest.mark.parametrize('content,code', [('{', 'PLAN_JSON_INVALID'), ('[]', 'PLAN_SCHEMA_INVALID'),
    ('null', 'PLAN_SCHEMA_INVALID'), ('{}', 'PLAN_SCHEMA_INVALID'),
    (json.dumps(fixture_proposal() | {'confidence': '0.9'}), 'PLAN_SCHEMA_INVALID'),
    (json.dumps(fixture_proposal() | {'url': 'unsafe'}), 'PLAN_SCHEMA_INVALID')])
def test_step9_transport_parsing_failures_have_no_plan(content, code):
    transport = FakePlannerTransport(content)
    with pytest.raises(PlanProposalError) as caught:
        asyncio.run(LLMPlannerAgent.with_planner_client(PlannerClient(transport)).propose_plan(
            fixture_intent(), build_default_registry().freeze()))
    assert caught.value.code == code and caught.value.stage == 'PLANNER'
    assert caught.value.cause_code == code and transport.call_count == 1


@pytest.mark.parametrize('error,code', [(TimeoutError('sensitive sentinel'), 'PLAN_CLIENT_UNAVAILABLE'),
    (RuntimeError('sensitive sentinel'), 'PLAN_CLIENT_ERROR')])
def test_step9_client_error_keeps_cause_not_sensitive_message(error, code):
    transport = FakePlannerTransport('', error=error)
    with pytest.raises(PlanProposalError) as caught:
        asyncio.run(PlannerClient(transport).propose(fixture_intent(), build_default_registry().freeze()))
    assert caught.value.code == code and caught.value.__cause__ is error
    assert 'sentinel' not in str(caught.value) and transport.call_count == 1


def test_step9_usage_only_from_explicit_provider_record():
    usage = PlannerTokenUsage(input_tokens=100, output_tokens=30)
    result = asyncio.run(PlannerClient(FakePlannerTransport(json.dumps(fixture_proposal()),
        token_usage=usage)).propose(fixture_intent(), build_default_registry().freeze()))
    assert result.token_usage == usage and result.token_usage.cost is None


def test_step9_prompt_schema_uses_snapshot_and_no_unregistered_ranking():
    class CheckingTransport:
        async def complete(self, *, system, user):
            from services.planner_client import PlannerReply
            schema = json.loads(system[system.index('{'):])
            names = schema['$defs']['PlannerStep']['properties']['capability_name']['enum']
            assert set(names) == {'product_retrieval', 'inventory_check', 'marketing_generation'}
            assert json.loads(user)['intent']['price_max'] == 5000.0
            return PlannerReply(json.dumps(fixture_proposal()))
    asyncio.run(PlannerClient(CheckingTransport()).propose(fixture_intent(), build_default_registry().freeze()))


@pytest.mark.parametrize('changes', [{'confidence': float('nan')}, {'confidence': 1.1},
    {'steps': [{'capability_name': 'x', 'inputs': {'price_max': 100}, 'depends_on': []}]}])
def test_step9_strict_schema(changes):
    with pytest.raises(ValidationError):
        PlannerProposal.model_validate(fixture_proposal() | changes)


def test_step9_benchmark_five_categories_and_preserved_old_dataset():
    from pathlib import Path
    from collections import Counter
    from evaluation.planner_benchmark import PlannerBenchmarkCase
    root = Path(__file__).resolve().parents[1] / 'evaluation'
    cases = [PlannerBenchmarkCase.model_validate(c) for c in json.loads(
        (root / 'planner_step9_cases.json').read_text(encoding='utf-8'))]
    assert len(cases) == len({c.case_id for c in cases}) == 500
    assert set(Counter(c.category for c in cases).values()) == {100}
    assert len(json.loads((root / 'planner_cases.json').read_text(encoding='utf-8'))) == 300


def test_step9_offline_rule_evidence_and_missing_after_not_perfect():
    from pathlib import Path
    from evaluation.planner_benchmark import PlannerBenchmarkCase, PlannerBenchmarkEvaluator, collect_evidence
    raw = json.loads((Path(__file__).resolve().parents[1] / 'evaluation' /
                      'planner_step9_cases.json').read_text(encoding='utf-8'))
    cases = [PlannerBenchmarkCase.model_validate(raw[i]) for i in (0, 100, 200, 300, 400)]
    rows = asyncio.run(collect_evidence(cases, build_default_registry().freeze()))
    # Repeated evaluation never invokes the rule or LLM again.
    with patch('services.query_planner.QueryPlanner.plan', side_effect=AssertionError('rerun forbidden')):
        report = PlannerBenchmarkEvaluator().evaluate(cases, rows)
        assert report == PlannerBenchmarkEvaluator().evaluate(cases, rows)
    assert report['rule']['plan_accuracy']['numerator'] == 4
    assert report['rule']['plan_accuracy']['denominator'] == 5
    assert report['rule']['step_precision']['rate'] == 2/3
    assert report['llm']['missing'] == 5 and report['llm']['plan_accuracy']['rate'] is None
    assert report['llm']['tokens']['input_tokens'] is None
    assert report['comparison']['paired_cases'] == 0
    assert len(report['rule']['cases']) == 5


def test_step9_synthetic_after_is_not_real_ab_evidence():
    from evaluation.planner_benchmark import PlannerBenchmarkCase, PlannerBenchmarkEvaluator, collect_evidence
    raw = fixture_intent()
    case = PlannerBenchmarkCase(case_id='test', category='simple_task', input_intent=raw,
        expected_status='accepted', expected_capabilities=[s['capability_name'] for s in fixture_proposal()['steps']],
        expected_dependencies=fixture_proposal()['dependencies'])
    fake = FakePlannerTransport(json.dumps(fixture_proposal()))
    rows = asyncio.run(collect_evidence([case], build_default_registry().freeze(),
        llm_agent=LLMPlannerAgent.with_planner_client(PlannerClient(fake))))
    report = PlannerBenchmarkEvaluator().evaluate([case], rows)
    assert report['llm']['plan_accuracy']['rate'] == 1.0
    assert report['comparison']['paired_cases'] == 0 and fake.call_count == 1
    assert report['llm']['tokens']['input_tokens'] is None


def test_step9_empty_benchmark_and_duplicate_evidence():
    from evaluation.planner_benchmark import PlannerBenchmarkCase, PlannerBenchmarkEvaluator, collect_evidence
    evaluator = PlannerBenchmarkEvaluator()
    assert evaluator.evaluate([], [])['rule']['plan_accuracy']['rate'] is None
    case = PlannerBenchmarkCase(case_id='test', category='simple_task', input_intent=fixture_intent(),
        expected_status='accepted', expected_capabilities=[], expected_dependencies=[])
    rows = asyncio.run(collect_evidence([case], build_default_registry().freeze()))
    with pytest.raises(ValueError, match='UNKNOWN_OR_DUPLICATE_EVIDENCE'):
        evaluator.evaluate([case], rows + rows)
    with pytest.raises(ValueError, match='DUPLICATE_CASE'):
        evaluator.evaluate([case, case], rows)


def test_step9_bad_llm_evidence_retained_without_rule_fallback():
    from evaluation.planner_benchmark import PlannerBenchmarkCase, PlannerBenchmarkEvaluator, collect_evidence
    case = PlannerBenchmarkCase(case_id='test', category='simple_task', input_intent=fixture_intent(),
        expected_status='accepted', expected_capabilities=['product_retrieval', 'inventory_check', 'marketing_generation'],
        expected_dependencies=fixture_proposal()['dependencies'])
    fake = FakePlannerTransport('{')
    rows = asyncio.run(collect_evidence([case], build_default_registry().freeze(),
        llm_agent=LLMPlannerAgent.with_planner_client(PlannerClient(fake))))
    report = PlannerBenchmarkEvaluator().evaluate([case], rows)
    assert report['llm']['eligible'] == 1 and report['llm']['missing'] == 0
    assert report['llm']['plan_accuracy']['rate'] == 0
    assert report['llm']['cases'][0]['error_code'] == 'PLAN_JSON_INVALID' and fake.call_count == 1


def test_step9_evidence_excludes_sensitive_inputs():
    from evaluation.planner_benchmark import PlannerBenchmarkEvidence
    assert not ({'query', 'prompt', 'raw_response', 'reasoning_summary', 'intent'}
                & set(PlannerBenchmarkEvidence.model_fields))


def test_step9_proposal_guard_existing_executor_end_to_end_fake_only():
    from tests.test_capability_execution import setup
    executor, _, context, ports = setup()
    transport = FakePlannerTransport(json.dumps(fixture_proposal()))
    agent = LLMPlannerAgent.with_planner_client(PlannerClient(transport))
    generated = asyncio.run(agent.propose_plan(context.intent, executor.snapshot))
    admitted = StepPlannerGuard().validate_generation(generated, context.intent, executor.snapshot,
                                                     context=context.workflow)
    assert admitted.success and all(not p.calls for p in ports)
    result = asyncio.run(executor.execute(admitted.execution_plan, context=context))
    assert result.error is None and len(result.completed_steps) == 3
    assert [len(p.calls) for p in ports] == [1, 1, 1]
    assert transport.call_count == 1 and agent._call_count == 1
    assert ports[0].calls[0]['query'] == context.intent.effective_query
    assert ports[0].calls[0]['num_items'] == context.workflow.top_k


def test_step9_generation_cannot_be_reused_with_changed_intent_or_registry():
    original, snapshot = fixture_intent(), build_default_registry().freeze()
    generated = asyncio.run(PlannerClient(FakePlannerTransport(json.dumps(fixture_proposal()))).propose(original, snapshot))
    changed = fixture_intent(price_max=3000.0)
    guard = StepPlannerGuard()
    assert guard.validate_generation(generated, original, snapshot).success
    assert guard.validate_generation(generated, changed, snapshot).error_code == 'INVALID_ARGUMENT'
    changed_registry = build_default_registry(registry_version='changed_registry').freeze()
    assert guard.validate_generation(generated, original, changed_registry).error_code == 'INVALID_ARGUMENT'


def test_step9_mutated_nested_proposal_is_revalidated():
    generated = asyncio.run(PlannerClient(FakePlannerTransport(json.dumps(fixture_proposal()))).propose(
        fixture_intent(), build_default_registry().freeze()))
    generated.proposal.steps.clear()
    result = StepPlannerGuard().validate_generation(generated, fixture_intent(), build_default_registry().freeze())
    assert not result.success and result.execution_plan is None


def test_step9_registered_business_write_still_forbidden():
    from models.workflow_capability_schema import RegistrySnapshot, capability_manifest_hash
    snapshot = build_default_registry().freeze()
    specs = tuple(s.model_copy(update={'side_effect_class': 'BUSINESS_WRITE'})
                  if s.name == 'product_retrieval' else s for s in snapshot.capabilities)
    changed = RegistrySnapshot(registry_version=snapshot.registry_version,
        capabilities=specs, manifest_hash=capability_manifest_hash(specs))
    assert StepPlannerGuard().validate(fixture_proposal(), fixture_intent(), changed).error_code == 'FORBIDDEN_CAPABILITY'


def test_step9_llm_unregistered_name_reaches_guard_not_execution():
    raw = fixture_proposal()
    raw['steps'][0]['capability_name'] = 'ranking'
    generated = asyncio.run(PlannerClient(FakePlannerTransport(json.dumps(raw))).propose(
        fixture_intent(), build_default_registry().freeze()))
    assert StepPlannerGuard().validate_generation(generated, fixture_intent(),
        build_default_registry().freeze()).error_code == 'UNKNOWN_CAPABILITY'


def test_step9_duplicate_json_keys_rejected():
    transport = FakePlannerTransport('{"task_type":"reject","task_type":"recommend"}')
    with pytest.raises(PlanProposalError, match='PLAN_JSON_INVALID'):
        asyncio.run(PlannerClient(transport).propose(fixture_intent(), build_default_registry().freeze()))


def test_step9_invalid_input_rejected_before_transport():
    transport = FakePlannerTransport('{}')
    with pytest.raises(PlanProposalError, match='INVALID_ARGUMENT'):
        asyncio.run(PlannerClient(transport).propose(None, build_default_registry().freeze()))
    assert transport.call_count == 0
