from copy import deepcopy
from unittest.mock import patch
import pytest
from pydantic import ValidationError
from models.rerank_candidate import RerankCandidate
from models.retrieval_candidate import RetrievalError
from services.product_catalog_adapter import CatalogProduct
from services.reranker import FakeReranker, CrossEncoderReranker, checked_rerank


def products():
    return [CatalogProduct(id=pid, name='手机', category='手机', price=1000., brand='品牌',
        features=['拍照'], description='隔离测试') for pid in ('a', 'b')]


def test_order_only_and_immutable_facts():
    original = products()
    snapshot = deepcopy(original)
    result = checked_rerank(FakeReranker(['b', 'a']), '旅行拍照', original)
    assert [p.id for p in result] == ['b', 'a']
    assert original == snapshot
    assert {p.id: p.model_dump() for p in result} == {p.id: p.model_dump() for p in original}


@pytest.mark.parametrize('order', [['a'], ['a', 'a'], ['a', 'foreign'], ['a', 'b', 'foreign']])
def test_not_allowed_to_change_candidate_set(order):
    with pytest.raises(RetrievalError, match='RERANKER_INVALID_OUTPUT'):
        checked_rerank(FakeReranker(order), '手机', products())


def test_price_field_forbidden_in_output_schema():
    with pytest.raises(ValidationError):
        RerankCandidate(product_id='a', score=1., price=1.)
    assert RerankCandidate(product_id='a', score=-5.).score == -5.


def test_failure_no_change_to_input():
    original = products()
    snapshot = deepcopy(original)
    with pytest.raises(RetrievalError):
        checked_rerank(FakeReranker(error=RetrievalError('RETRIEVAL_RERANK_FAILED')), '手机', original)
    assert original == snapshot


def test_mutating_provider_cannot_change_facts():
    class Mutating:
        def rerank(self, query, candidates):
            candidates[0].features.clear()
            return [RerankCandidate(product_id=p.id, score=0.) for p in candidates]
    original = products()
    result = checked_rerank(Mutating(), '手机', original)
    assert original[0].features == result[0].features == ['拍照']


def test_empty_and_unknown_exception():
    assert checked_rerank(FakeReranker(), '手机', []) == []
    with pytest.raises(ArithmeticError):
        checked_rerank(FakeReranker(error=ArithmeticError('bug')), '手机', products())


def test_cross_encoder_requires_model_path(tmp_path):
    with pytest.raises(RetrievalError):
        CrossEncoderReranker(tmp_path / 'missing')


def test_base_encoder_is_not_silently_random_classifier(tmp_path):
    import json
    (tmp_path / 'config.json').write_text(json.dumps({'architectures': ['BertModel']}), encoding='utf-8')
    (tmp_path / 'model.safetensors').write_bytes(b'fixture-only-not-loaded')
    with pytest.raises(RetrievalError, match='RERANKER_CHECKPOINT_INVALID'):
        CrossEncoderReranker(tmp_path)
