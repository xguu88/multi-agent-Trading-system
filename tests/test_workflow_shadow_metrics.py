"""Pure recorded evidence only; no runners, Agents, stores, or paid generation."""
from concurrent.futures import ThreadPoolExecutor
import ast
from pathlib import Path

import pytest

from models.schemas import StockState
from models.workflow_shadow_result import (WorkflowShadowResult, ShadowBranchResult,
    ShadowRecommendationSummary, ShadowLatency)
from models.workflow_shadow_metrics import WorkflowShadowMetrics
from services.workflow_shadow_runner import ResultComparator
from services.workflow_shadow_metrics import WorkflowShadowMetricsService, ShadowMetricsInputError


def evidence(request_id='R001', *, ids=('A','B'), new_ids=None, stock=2,new_stock=None,
             strategy='value', new_strategy='value', legacy_failed=False,
             workflow_failed=False, latency=10.0, unknown=False):
    def branch(side, failed, product_ids, quantity,policy):
        if failed:
            return ShadowBranchResult(status='OLD_FAILED' if side == 'old' else 'NEW_FAILED',
                executed=True,source='read_only_port',error_code='SHADOW_BRANCH_FAILED',error_type='RuntimeError')
        states = {pid:StockState(stock=None if unknown else quantity,
            status='unknown' if unknown else 'confirmed_in_stock',source='unknown' if unknown else 'database')
            for pid in product_ids}
        return ShadowBranchResult(status='SUCCESS',executed=True,source='snapshot_replay',
            result=ShadowRecommendationSummary(product_ids=list(product_ids),product_count=len(product_ids),
                strategy=policy,inventory_status=states,marketing_empty=not product_ids))
    old = branch('old',legacy_failed,ids,stock,strategy)
    new = branch('new',workflow_failed,ids if new_ids is None else new_ids,
                 stock if new_stock is None else new_stock,new_strategy)
    return WorkflowShadowResult(request_id=request_id,old_result=old,new_result=new,
        comparison=ResultComparator.compare(old,new),latency=ShadowLatency(old_ms=2.0,new_ms=latency,
        comparison_ms=0.1,total_ms=latency+2.1,new_minus_old_ms=None if legacy_failed or workflow_failed else latency-2.0))


def test_empty_data_is_inconclusive_not_zero_failure_safety_claim():
    stats = WorkflowShadowMetricsService().aggregate()
    assert stats.total_requests == 0 and stats.status == 'INCONCLUSIVE' and stats.reason == 'NO_DATA'
    assert stats.match_rate is stats.failure_rate is None
    assert stats.latency_p50 is stats.latency_p95 is stats.latency_p99 is None


def test_complete_match_and_dimension_rates():
    engine = WorkflowShadowMetricsService(min_samples=1)
    assert engine.record(evidence()) is True
    stats = engine.aggregate()
    assert stats.total_requests == stats.matched_requests == stats.comparable_requests == 1
    assert stats.match_rate == stats.comparable_match_rate == stats.comparison_coverage == 1.0
    assert stats.product_match_rate == stats.inventory_match_rate == stats.strategy_match_rate == 1.0
    assert stats.failure_rate == 0.0 and stats.status == 'OBSERVATIONS_AVAILABLE'
    assert stats.observation_only and not hasattr(stats,'safe_to_increase')


def test_partial_product_overlap_is_not_exact_ordered_match():
    engine = WorkflowShadowMetricsService(min_samples=1)
    engine.record(evidence(new_ids=('A','C')))
    stats = engine.aggregate()
    assert stats.mismatch_requests == 1 and stats.matched_requests == 0
    assert stats.product_match_rate == 0.0 and stats.failure_rate == 0.0


def test_ranking_order_difference_is_a_product_mismatch():
    engine = WorkflowShadowMetricsService(min_samples=1)
    engine.record(evidence(new_ids=('B','A')))
    stats = engine.aggregate()
    assert stats.product_match_rate == 0.0 and stats.inventory_match_rate == 1.0


def test_inventory_difference_detected_without_inventory_queries():
    engine = WorkflowShadowMetricsService(min_samples=1)
    engine.record(evidence(new_stock=3))
    stats = engine.aggregate()
    assert stats.product_match_rate == 1.0 and stats.inventory_match_rate == 0.0
    assert stats.mismatch_requests == 1


def test_strategy_difference_detected_without_resolving_or_updating_experiment():
    engine = WorkflowShadowMetricsService(min_samples=1)
    engine.record(evidence(new_strategy='relevance'))
    stats = engine.aggregate()
    assert stats.strategy_match_rate == 0.0 and stats.mismatch_requests == 1


@pytest.mark.parametrize('old_fail,new_fail', [(True,False),(False,True),(True,True)])
def test_failed_branches_count_union_once(old_fail,new_fail):
    engine = WorkflowShadowMetricsService(min_samples=1)
    engine.record(evidence(legacy_failed=old_fail,workflow_failed=new_fail))
    stats = engine.aggregate()
    assert stats.legacy_failed == int(old_fail) and stats.workflow_failed == int(new_fail)
    assert stats.both_failed == int(old_fail and new_fail)
    assert stats.failed_requests == 1 and stats.failure_rate == 1.0
    assert stats.total_requests == 1 and stats.comparable_requests == 0
    assert stats.latency_sample_count == (0 if new_fail else 1)
    assert stats.status == 'INCONCLUSIVE'


def test_mixed_match_failure_and_unknown_denominators():
    engine = WorkflowShadowMetricsService(min_samples=1)
    for record in (evidence('match'), evidence('mismatch',new_ids=('C','D')),
                   evidence('failed',legacy_failed=True,workflow_failed=True),
                   evidence('unknown',new_strategy=None)):
        engine.record(record)
    stats = engine.aggregate()
    assert stats.total_requests == 4 and stats.matched_requests == 1
    assert stats.match_rate == stats.failure_rate == 0.25
    assert stats.comparison_coverage == 0.5 and stats.comparable_match_rate == 0.5
    assert stats.inconclusive_requests == 1 and stats.comparable_requests == 2
    assert stats.product_comparisons == 3 and stats.strategy_comparisons == 2


def test_missing_strategy_not_guessed_from_other_metrics():
    engine = WorkflowShadowMetricsService(min_samples=1)
    engine.record(evidence(strategy=None,new_strategy=None))
    stats = engine.aggregate()
    assert stats.inconclusive_requests == 1 and stats.strategy_match_rate is None
    assert stats.strategy_comparisons == 0 and stats.status == 'INCONCLUSIVE'


def test_unknown_inventory_not_counted_as_a_confirmed_match():
    engine = WorkflowShadowMetricsService(min_samples=1)
    engine.record(evidence(unknown=True))
    stats = engine.aggregate()
    assert stats.inconclusive_requests == 1 and stats.inventory_match_rate is None
    assert stats.inventory_comparisons == 0


def test_empty_recommendations_can_match_without_made_up_stock():
    engine = WorkflowShadowMetricsService(min_samples=1)
    engine.record(evidence(ids=()))
    assert engine.aggregate().matched_requests == 1


def test_data_integrity_failure_does_not_trust_forged_match_label():
    engine = WorkflowShadowMetricsService(min_samples=1)
    record = evidence(new_ids=('A','C'))
    forged = record.model_copy(update={'comparison':record.comparison.model_copy(update={'outcome':'MATCH'})})
    assert engine.record(forged)
    stats = engine.aggregate()
    assert stats.shadow_failed == stats.failed_requests == 1 and stats.matched_requests == 0
    assert stats.failure_rate == 1.0 and stats.status == 'INCONCLUSIVE'
    assert stats.shadow_failure_scope == 'inconsistent_result_evidence_only'


def test_inconsistent_failure_label_does_not_double_count_failure_request():
    engine = WorkflowShadowMetricsService(min_samples=1)
    record = evidence(legacy_failed=True)
    record = record.model_copy(update={'comparison':record.comparison.model_copy(update={'outcome':'MATCH'})})
    engine.record(record)
    stats = engine.aggregate()
    assert stats.legacy_failed == stats.shadow_failed == 1 and stats.failed_requests == 1


def test_linear_percentiles_of_successful_new_shadow_latencies():
    engine = WorkflowShadowMetricsService(min_samples=1)
    for i in (5,1,4,2,3): engine.record(evidence(str(i),latency=float(i)))
    stats = engine.aggregate()
    assert stats.latency_p50 == 3.0
    assert stats.latency_p95 == pytest.approx(4.8)
    assert stats.latency_p99 == pytest.approx(4.96)
    assert stats.latency_basis == 'new_shadow_port_wall_clock_ms'
    assert stats.latency_sample_count == 5


def test_failed_new_attempt_latency_is_excluded():
    engine = WorkflowShadowMetricsService(min_samples=1)
    engine.record(evidence('good',latency=4.0))
    engine.record(evidence('bad',workflow_failed=True,latency=5000.0))
    assert engine.aggregate().latency_p99 == 4.0


def test_default_minimum_is_thirty_comparable_samples_not_thirty_failures():
    engine = WorkflowShadowMetricsService()
    for i in range(29): engine.record(evidence(str(i)))
    for i in range(10): engine.record(evidence('fail'+str(i),legacy_failed=True))
    before = engine.aggregate()
    assert before.total_requests == 39 and before.status == 'INCONCLUSIVE'
    engine.record(evidence('thirtieth'))
    after = engine.aggregate()
    assert after.comparable_requests == 30 and after.status == 'OBSERVATIONS_AVAILABLE'
    assert after.failure_rate == 0.25  # still observational, never SAFE or cutover


def test_duplicate_identical_request_is_idempotent_inside_window():
    engine = WorkflowShadowMetricsService(min_samples=1)
    record = evidence()
    assert engine.record(record) and engine.record(record) is False
    assert engine.aggregate().total_requests == 1


def test_conflicting_same_id_rejected_without_mutating_existing_stats():
    engine = WorkflowShadowMetricsService(min_samples=1)
    engine.record(evidence())
    before = engine.aggregate()
    with pytest.raises(ShadowMetricsInputError) as caught: engine.record(evidence(new_stock=3))
    assert caught.value.code == 'METRICS_REQUEST_ID_CONFLICT' and engine.aggregate() == before


def test_bounded_window_evicts_oldest_observation_and_recalculates():
    engine = WorkflowShadowMetricsService(min_samples=1,max_samples=2)
    engine.record(evidence('fail',legacy_failed=True))
    engine.record(evidence('match-1',latency=2.0))
    engine.record(evidence('match-2',latency=4.0))
    stats = engine.aggregate()
    assert stats.total_requests == 2 and stats.failed_requests == 0
    assert stats.match_rate == 1.0 and stats.latency_p50 == 3.0


def test_only_workflow_shadow_results_are_accepted():
    engine = WorkflowShadowMetricsService()
    with pytest.raises(ShadowMetricsInputError) as caught: engine.record({'error_code':'SHADOW_FAILED'})
    assert caught.value.code == 'METRICS_TYPED_RESULT_REQUIRED'
    assert engine.aggregate().total_requests == 0


def test_invalid_constructed_result_is_rejected_before_recording():
    engine = WorkflowShadowMetricsService()
    record = evidence()
    invalid = record.model_copy(update={'latency':record.latency.model_copy(update={'new_ms':float('nan')})})
    with pytest.raises(ShadowMetricsInputError) as caught: engine.record(invalid)
    assert caught.value.code == 'METRICS_INVALID_RESULT' and engine.aggregate().total_requests == 0


def test_concurrent_unique_records_and_aggregates_are_consistent():
    engine = WorkflowShadowMetricsService(min_samples=10)
    def work(i):
        recorded = engine.record(evidence(str(i),legacy_failed=i % 4 == 0))
        stats = engine.aggregate()
        assert stats.failed_requests + stats.matched_requests == stats.total_requests
        return recorded
    with ThreadPoolExecutor(max_workers=8) as executor:
        assert all(executor.map(work,range(200)))
    stats = engine.aggregate()
    assert stats.total_requests == 200 and stats.legacy_failed == stats.failed_requests == 50
    assert stats.matched_requests == 150 and stats.match_rate == 0.75


def test_concurrent_duplicate_records_count_once():
    engine = WorkflowShadowMetricsService(min_samples=1)
    record = evidence()
    with ThreadPoolExecutor(max_workers=8) as executor:
        accepted = list(executor.map(engine.record,[record]*100))
    assert sum(accepted) == 1 and engine.aggregate().total_requests == 1


def test_only_compact_flags_and_fingerprint_are_retained():
    engine = WorkflowShadowMetricsService(min_samples=1)
    record = evidence(ids=('CATALOG_PRODUCT_SENTINEL',))
    before = record.model_dump_json()
    engine.record(record)
    assert record.model_dump_json() == before
    assert 'CATALOG_PRODUCT_SENTINEL' not in repr(tuple(engine._records.values()))
    assert not hasattr(tuple(engine._records.values())[0],'result')


def test_instance_recreation_has_no_false_persistence_claim():
    engine = WorkflowShadowMetricsService(min_samples=1)
    engine.record(evidence())
    assert WorkflowShadowMetricsService().aggregate().status == 'INCONCLUSIVE'


@pytest.mark.parametrize('policy', [{'min_samples':0},{'min_samples':True},
    {'max_samples':0},{'min_samples':3,'max_samples':2},{'max_samples':100001}])
def test_invalid_window_policy_rejected(policy):
    with pytest.raises(ShadowMetricsInputError): WorkflowShadowMetricsService(**policy)


def test_aggregate_schema_roundtrip():
    engine = WorkflowShadowMetricsService(min_samples=1)
    engine.record(evidence())
    stats = engine.aggregate()
    assert WorkflowShadowMetrics.model_validate_json(stats.model_dump_json()) == stats


def test_statistics_do_not_call_runners_agents_or_storage(monkeypatch):
    import socket,sqlite3,redis,redis.asyncio
    from services.workflow_shadow_runner import WorkflowShadowRunner
    def denied(*args,**kwargs): pytest.fail('Side effect or re-execution attempted')
    async def denied_async(*args,**kwargs): pytest.fail('Side effect or re-execution attempted')
    record = evidence()
    with monkeypatch.context() as guard:
        guard.setattr(socket.socket,'connect',denied)
        guard.setattr(sqlite3,'connect',denied)
        guard.setattr(redis.Redis,'execute_command',denied)
        guard.setattr(redis.asyncio.Redis,'execute_command',denied_async)
        guard.setattr(WorkflowShadowRunner,'compare',denied_async)
        engine = WorkflowShadowMetricsService(min_samples=1)
        engine.record(record)
        assert engine.aggregate().matched_requests == 1


def test_statistics_imports_no_business_or_persistence_modules():
    tree = ast.parse(Path('services/workflow_shadow_metrics.py').read_text(encoding='utf-8'))
    forbidden = ('agents','orchestrator','redis','sqlalchemy','services.memory','services.order',
        'services.mcp','services.query_workflow_service','services.workflow_mirror_runtime')
    assert not any(isinstance(n,ast.ImportFrom) and n.module and n.module.startswith(forbidden) for n in ast.walk(tree))
