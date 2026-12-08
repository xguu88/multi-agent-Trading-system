"""Stage 5.2 pure rules: no Agent, storage, transport or paid generation."""
import json

import pytest
from pydantic import ValidationError

from models.query_intent_schema import (
    ClarificationResult, NaturalLanguageRequest, ValidatedUserIntent,
)
from services.query_parser import QueryParser


def intent(**updates):
    return ValidatedUserIntent(raw_query='推荐手机', effective_query='推荐手机',
                               confidence=1.0, source='RULE', **updates)


def test_travel_camera_budget():
    result = QueryParser().parse('旅行拍照手机，预算5000以内')
    assert result.categories == ['手机']
    assert result.price_min is None and result.price_max == 5000
    assert result.positive_features == ['拍照'] and result.occasion == '旅行'
    assert not result.needs_clarification and result.source == 'RULE'


def test_excluded_brand_is_not_positive():
    result = QueryParser().parse('不要Apple，预算5000以内手机')
    assert result.excluded_brands == ['Apple'] and result.brands == []
    assert result.price_max == 5000 and not result.needs_clarification


def test_multiple_categories_order_dedup():
    result = QueryParser().parse('推荐耳机和手机和耳机')
    assert result.categories == ['耳机', '手机']
    assert not result.needs_clarification


def test_bundle_budget_does_not_become_per_product_budget():
    result = QueryParser().parse('手机和耳机各一个，总预算5000')
    assert isinstance(result, ClarificationResult)
    assert result.needs_clarification and result.reason == 'unsupported_bundle_budget'
    assert result.price_min is None and result.price_max is None


@pytest.mark.parametrize('message,reason', [
    ('手机3000以上2000以内', 'price_conflict'),
    ('只要Apple手机，不要Apple', 'brand_conflict'),
    ('推荐空气炸锅', 'unknown_category'),
    ('手机和空气炸锅', 'unrecognized_requirement'),
    ('预算五千以内手机', 'unsupported_price'),
    ('5000美元以内手机', 'unsupported_price'),
    ('预算-100手机', 'unsupported_price'),
    ('预算5k手机', 'unsupported_price'),
    ('手机5000以内或者7000以内', 'ambiguous_price'),
    ('不是不要Apple手机', 'ambiguous_negation'),
    ('不要Foo手机', 'unresolved_negation'),
    ('不要耳机，推荐手机', 'unsupported_category_exclusion'),
    ('拍照好且不要拍照的手机', 'feature_conflict'),
    ('手机低于5000元', 'unsupported_price'),
    ('手机5000以内但是预算改成6000', 'ambiguous_price'),
    ('不要Apple和耳机，推荐手机', 'unsupported_category_exclusion'),
    ('不要Apple但是华为手机', 'ambiguous_negation'),
    ('Applepine手机', 'unrecognized_requirement'),
    ('手机，预算' + '9' * 500 + '以内', 'unsupported_price'),
])
def test_hard_constraint_ambiguity_fails_closed(message, reason):
    result = QueryParser().parse(message)
    assert isinstance(result, ClarificationResult) and result.reason == reason
    assert result.needs_clarification and result.clarification_question.strip()
    assert result.raw_query == message and result.effective_query == message
    # Contradictory partial fields are not released as actionable constraints.
    assert result.brands == [] and result.excluded_brands == []
    assert result.price_min is None and result.price_max is None


@pytest.mark.parametrize('message,minimum,maximum', [
    ('手机5000以内', None, 5000),
    ('手机，预算5000', None, 5000),
    ('手机，不超过5000元', None, 5000),
    ('手机3000以上', 3000, None),
    ('手机，至少3000元', 3000, None),
    ('手机，3000到5000元', 3000, 5000),
    ('手机价格3000-5000', 3000, 5000),
    ('手机，预算0以内', None, 0),
    ('手机，预算4999.5以内', None, 4999.5),
])
def test_supported_prices(message, minimum, maximum):
    result = QueryParser().parse(message)
    assert not result.needs_clarification
    assert result.price_min == minimum and result.price_max == maximum


@pytest.mark.parametrize('message,brands,excluded', [
    ('Apple手机', ['Apple'], []),
    ('不要apple手机', [], ['Apple']),
    ('不要Apple和华为手机', [], ['Apple', '华为']),
    ('不要Apple，但要小米手机', ['小米'], ['Apple']),
    ('推荐华为或小米手机', ['华为', '小米'], []),
])
def test_brand_scope(message, brands, excluded):
    result = QueryParser().parse(message)
    assert not result.needs_clarification
    assert result.brands == brands and result.excluded_brands == excluded


def test_long_query_preserves_tail_and_original_whitespace():
    message = ' ' * 1900 + '推荐手机，不要Apple，预算5000以内'
    result = QueryParser().parse(message)
    assert not result.needs_clarification
    assert result.raw_query == message and result.effective_query == message
    assert result.price_max == 5000 and result.excluded_brands == ['Apple']


@pytest.mark.parametrize('message', ['', '   ', 'x' * 2001, 123, None, True])
def test_invalid_request(message):
    with pytest.raises(ValidationError):
        NaturalLanguageRequest(message=message)
    with pytest.raises(ValidationError):
        QueryParser().parse(message)


def test_request_is_message_only_and_forbids_client_intent():
    with pytest.raises(ValidationError):
        NaturalLanguageRequest(message='推荐手机', source='RULE')


@pytest.mark.parametrize('updates', [
    {'price_min': 5000.0, 'price_max': 3000.0},
    {'brands': ['Apple'], 'excluded_brands': ['apple']},
    {'positive_features': ['拍照'], 'negative_features': ['拍照']},
    {'needs_clarification': True},
    {'needs_clarification': False, 'clarification_question': '请问预算？'},
    {'needs_clarification': True, 'clarification_question': ' '},
    {'price_min': -1.0}, {'price_max': float('inf')},
    {'price_max': '5000'}, {'price_max': True},
    {'categories': '手机'}, {'categories': [123]},
    {'categories': ['']}, {'categories': [' ' ]},
    {'categories': ['手机'] * 17}, {'categories': ['x' * 129]},
    {'needs_clarification': 'false'}, {'unexpected': 'secret'},
])
def test_schema_rejects_invalid_fields_and_relationships(updates):
    with pytest.raises(ValidationError):
        intent(**updates)


@pytest.mark.parametrize('confidence', [-0.1, 1.1, '0.8', True, float('nan')])
def test_confidence_is_strict_finite_bounded(confidence):
    with pytest.raises(ValidationError):
        ValidatedUserIntent(raw_query='手机', effective_query='手机',
                            confidence=confidence, source='RULE')


def test_schema_deduplicates_without_changing_order():
    result = intent(categories=['手机', '耳机', '手机'])
    assert result.categories == ['手机', '耳机']


def test_roundtrip_and_clarification_contract():
    result = QueryParser().parse('推荐未知商品')
    restored = ClarificationResult.model_validate_json(result.model_dump_json())
    assert restored == result
    assert json.loads(result.model_dump_json())['reason'] == 'unknown_category'
    with pytest.raises(ValidationError):
        ClarificationResult(raw_query='手机', effective_query='手机', confidence=0.0,
                            source='RULE', reason='unknown_category',
                            clarification_question='哪个类目？', needs_clarification=False)


def test_pure_parser_does_not_call_services(monkeypatch):
    import socket
    def forbidden(*args, **kwargs):
        raise AssertionError('Parser must not use network')
    # Restore before the existing global fixture closes its asyncio MemoryStore;
    # on Windows, even an empty event loop needs a local socket pair.
    with monkeypatch.context() as guard:
        guard.setattr(socket.socket, 'connect', forbidden)
        assert not QueryParser().parse('推荐手机和耳机').needs_clarification


def test_parser_import_has_no_storage_transport_or_llm_dependency():
    import ast
    from pathlib import Path
    tree = ast.parse(Path('services/query_parser.py').read_text(encoding='utf-8'))
    imports = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    # Stage9.3 permits the finite local ontology normalizer, not any business client.
    assert imports == ['__future__', 'models.query_intent_schema', 'services.query_normalizer']


def test_negative_feature_is_explicit_not_invented():
    result = QueryParser().parse('推荐手机，不要长焦')
    assert not result.needs_clarification
    assert result.negative_features == ['长焦']


def test_specific_feature_exclusion_does_not_negate_general_interest():
    result = QueryParser().parse('拍照手机，不要长焦')
    assert not result.needs_clarification
    assert result.positive_features == ['拍照'] and result.negative_features == ['长焦']


def test_clarification_rejects_actionable_partial_fields():
    with pytest.raises(ValidationError):
        ClarificationResult(raw_query='手机和耳机各一件', effective_query='手机和耳机各一件',
                            confidence=0.0, source='RULE', reason='unsupported_bundle_budget',
                            clarification_question='请分别说明预算', categories=['手机'])


def test_clarification_boolean_cannot_be_integer():
    with pytest.raises(ValidationError):
        ClarificationResult(raw_query='手机', effective_query='手机', confidence=0.0,
                            source='RULE', reason='unknown_category',
                            clarification_question='哪个品类？', needs_clarification=1)


def test_many_repeated_mentions_do_not_exceed_unique_term_limit():
    result = QueryParser().parse('推荐' + '手机和' * 25 + '耳机')
    assert not result.needs_clarification and result.categories == ['手机', '耳机']
