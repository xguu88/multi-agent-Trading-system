"""Evidence-only V2 A/B metrics, no Runtime invocation in the Evaluator."""
from unittest.mock import patch
import pytest
from pydantic import ValidationError
from evaluation.planner_ab_evaluator import CapabilityPlannerABEvaluator
from evaluation.planner_v2_evidence import PlannerV2Case, PlannerV2Evidence, ResponseGuardEvidence
from services.planner_client import planner_intent_hash
from tests.test_step12_planner_integration import NAMES, snapshot, intent, execute_fake, response_guard


def case(ident='one'):
    return PlannerV2Case(case_id=ident,expected_status='accepted',expected_capabilities=NAMES,
        snapshot=snapshot(),intent_hash=planner_intent_hash(intent()))


def row(source='LLM',**changes):
    snap=snapshot()
    return PlannerV2Evidence(**(dict(case_id='one',source=source,
        provenance='synthetic_test' if source=='LLM' else 'rule_execution',
        registry_version=snap.registry_version,manifest_hash=snap.manifest_hash,
        intent_hash=planner_intent_hash(intent()),status='accepted',capabilities=NAMES,guard_pass=True)|changes))


def test_plan_build_not_counted_execution():
    result=CapabilityPlannerABEvaluator().evaluate([case()],[row()])['llm']
    assert result['plan_accuracy']['rate']==1
    assert result['execution_success_rate']['rate'] is None
    assert result['execution_success_rate']['missing_evidence']==1


def test_actual_execution_plus_response_guard_required():
    (_,state),_,_=execute_fake()
    evidence=row(capability_evidence=state.evidence,response_guard=ResponseGuardEvidence.from_result(response_guard(state)))
    result=CapabilityPlannerABEvaluator().evaluate([case()],[evidence])
    assert result['llm']['execution_success_rate']['rate']==1
    assert result['comparison']['real_paired_cases']==0
    assert all(v is None for v in result['comparison']['improvement'].values())
    without_guard=evidence.model_copy(update={'response_guard':None})
    assert CapabilityPlannerABEvaluator().evaluate([case()],[without_guard])['llm']['execution_success_rate']['rate'] is None


def test_guard_failure_not_execution_success():
    (_,state),_,_=execute_fake()
    evidence=row(capability_evidence=state.evidence,
        response_guard=ResponseGuardEvidence(success=False,error_code='INVALID_MARKETING_CONTENT'))
    assert CapabilityPlannerABEvaluator().evaluate([case()],[evidence])['llm']['execution_success_rate']['rate']==0


def test_over_under_unknown_dependency_metrics_and_failed_case_retained():
    evidence=row(status='rejected',guard_pass=False,error_code='PLANNER_UNKNOWN_CAPABILITY',
        capabilities=('product_retrieval','google_search'))
    result=CapabilityPlannerABEvaluator().evaluate([case()],[evidence])['llm']
    assert result['plan_accuracy']['rate']==0 and result['capability_valid_rate']['rate']==0
    assert result['over_planning_rate']['rate']==1 and result['under_planning_rate']['rate']==1
    assert result['dependency_satisfaction']['rate'] is None
    assert result['cases'][0]['status']=='rejected'
    bad_order=row(status='rejected',guard_pass=False,error_code='PLANNER_MISSING_DEPENDENCY',capabilities=tuple(reversed(NAMES)))
    assert CapabilityPlannerABEvaluator().evaluate([case()],[bad_order])['llm']['dependency_satisfaction']['rate']==0


def test_failure_without_proposal_counts_plan_error_not_unknown_capability_success():
    evidence=row(status='failure',capabilities=None,guard_pass=None,error_code='PLANNER_JSON_INVALID')
    result=CapabilityPlannerABEvaluator().evaluate([case()],[evidence])['llm']
    assert result['plan_accuracy']['denominator']==1 and result['plan_accuracy']['rate']==0
    assert result['capability_valid_rate']['rate'] is None


def test_missing_snapshot_or_intent_mismatch_not_success():
    for evidence in ([],[row(manifest_hash='0'*64)],[row(intent_hash='0'*64)]):
        result=CapabilityPlannerABEvaluator().evaluate([case()],evidence)['llm']
        assert result['plan_accuracy']['rate'] is None and result['plan_accuracy']['missing_evidence']==1


def test_empty_and_duplicates_rejected():
    value=CapabilityPlannerABEvaluator()
    assert value.evaluate([],[])['rule']['plan_accuracy']['rate'] is None
    with pytest.raises(ValueError): value.evaluate([case()],[row(),row()])
    with pytest.raises(ValueError): value.evaluate([case(),case()],[])
    with pytest.raises(ValueError): value.evaluate([case()],[row(case_id='unknown')])


def test_evaluator_never_executes_and_repeatable():
    from agents.llm_planner_agent import LLMPlannerAgent
    from orchestrator.capability_graph_executor import CapabilityGraphExecutor
    evaluator=CapabilityPlannerABEvaluator()
    with patch.object(LLMPlannerAgent,'run',side_effect=AssertionError('executed')), \
         patch.object(CapabilityGraphExecutor,'execute',side_effect=AssertionError('executed')):
        a=evaluator.evaluate([case()],[row(),row('RULE')])
        assert a==evaluator.evaluate([case()],[row(),row('RULE')])
    assert a['rule']['plan_accuracy']['rate']==a['llm']['plan_accuracy']['rate']==1


@pytest.mark.parametrize('changes',[{'provenance':'rule_execution'},{'guard_pass':False},
    {'query':'private'},{'response_guard':ResponseGuardEvidence(success=True)}, {'capability_evidence':()}])
def test_evidence_schema_rejects_inconsistent_or_sensitive_fields(changes):
    with pytest.raises(ValidationError): row(**changes)
