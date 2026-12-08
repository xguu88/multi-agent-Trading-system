import pytest
from evaluation.metrics.ranking_metrics import ranking_metrics


def test_rag_known_ranking():
    result = ranking_metrics(['B', 'X', 'A'], {'A': 1, 'B': 1})
    assert result['recall_at_1'] == .5
    assert result['recall_at_3'] == 1
    assert result['precision_at_3'] == pytest.approx(2/3)
    assert result['precision_at_5'] == .4
    assert result['hit_rate_at_3'] == 1
    assert 0 < result['ndcg_at_3'] < 1
