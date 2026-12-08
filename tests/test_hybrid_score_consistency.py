"""I-07: deterministic semantic hits, isolated HTTP pipelines, no real services."""
import asyncio
import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

import agents.product_rec_agent as module
from agents.product_rec_agent import ProductRecAgent
from models.schemas import Product, ProductRecResult, UserProfile, InventoryResult, StockState
from models.tool_schemas import BatchStockResponse
from agents.inventory_agent import InventoryAgent
from services.hybrid_retrieval import blend_candidates
from services.recommendation_validation import select_products, build_response
from services.recommendation_memory import RecommendationMemory
from services.mcp_client import MCPClient
from tests.test_memory_adaptation import store, wire_pipeline


def run(coro): return asyncio.run(coro)


def product(pid, price=200, **kwargs):
    return Product(product_id=pid, name=pid, category='手机', brand='Apple',
                   price=price, stock=5, **kwargs)


class Source:
    product_repository = None
    def __init__(self, products, hits):
        self.products, self.hits = products, hits
        self.search_calls = self.semantic_calls = 0
    async def search_products(self):
        self.search_calls += 1
        return [p.model_copy(deep=True) for p in self.products]
    async def semantic_search_products(self, query, top_k):
        self.semantic_calls += 1
        return {'hits': [{'product_id': pid, 'similarity': score} for pid, score in self.hits.items()]}


@pytest.fixture(autouse=True)
def isolate(monkeypatch):
    monkeypatch.setattr(module, 'MOCK_PRODUCTS', [])
    monkeypatch.setattr(module, 'SEMANTIC_CANDIDATES', [])
    async def forbidden(*args, **kwargs): raise AssertionError('No real MCP tool calls')
    monkeypatch.setattr(MCPClient, 'call_tool', forbidden)


def agent(products=None, hits=None):
    instance = ProductRecAgent()
    instance.product_query_service = Source(products or [product('A'), product('B')],
                                            hits if hits is not None else {'A': .2, 'B': .9})
    return instance


def test_semantic_component_survives_second_pass_without_recall():
    instance = agent()
    async def scenario():
        recalled = await instance.run(query='手机', num_items=2)
        original = [(p.product_id, p.score, p.model_dump()) for p in recalled.products]
        assert recalled.success and recalled.products[0].score > recalled.products[1].score
        ranked = await instance.run(query='手机', candidates=recalled.products, num_items=2, strategy='relevance')
        assert ranked.success
        assert [p.product_id for p in ranked.products] == ['B', 'A']
        assert [p.score for p in ranked.products] == [p.score for p in recalled.products]
        assert ranked.data['rag_used'] is True
        assert original == [(p.product_id, p.score, p.model_dump()) for p in recalled.products]
        assert instance.product_query_service.search_calls == instance.product_query_service.semantic_calls == 1
    run(scenario())


def test_final_selection_retains_ranked_score_and_candidate_facts():
    original = product('A', score=1)
    ranked = original.model_copy(update={'score': 99, 'price': 1, 'stock': 999})
    selected = select_products([original], [ranked, product('FOREIGN', score=100)], {'A', 'FOREIGN'}, 3)
    assert len(selected) == 1 and selected[0].score == 99
    # Ranking does not become an authority for catalog price, stock, brand etc.
    assert selected[0].price == 200 and selected[0].stock == 5
    assert selected[0] is not original and selected[0] is not ranked
    assert original.score == 1


def test_profile_scores_recomputed_once_without_losing_semantics():
    products = [product('A'), product('B')]
    products[1].category = '耳机'
    instance = agent(products, {'A': .2, 'B': .2})
    async def scenario():
        recalled = await instance.run(query='推荐', num_items=2)
        for category in ['手机', '耳机']:
            profile = UserProfile(user_id='u', preferred_categories=[category])
            ranked = await instance.run(query='推荐', user_profile=profile, candidates=recalled.products,
                                        num_items=2, strategy='relevance')
            assert ranked.products[0].category == category
            base = {p.product_id: p.score for p in recalled.products}
            assert ranked.products[0].score == base[ranked.products[0].product_id] + 8
            repeated = await instance.run(query='推荐', user_profile=profile, candidates=ranked.products,
                                          num_items=2, strategy='relevance')
            assert [p.score for p in repeated.products] == [p.score for p in ranked.products]
    run(scenario())


@pytest.mark.parametrize('weight', [0, .2, .4, 1])
def test_formula_weight_and_negative_similarity(monkeypatch, weight):
    instance = agent(hits={'A': -.5, 'B': .9})
    monkeypatch.setattr(module.get_settings(), 'rag_semantic_weight', weight)
    async def scenario():
        recalled = await instance.run(query='手机', num_items=2)
        ranked = await instance.run(query='手机', candidates=recalled.products, num_items=2, strategy='relevance')
        expected = {'A': round(46 + 100 * weight * -.5, 4), 'B': round(46 + 100 * weight * .9, 4)}
        assert {p.product_id: p.score for p in recalled.products} == expected
        assert {p.product_id: p.score for p in ranked.products} == expected
    run(scenario())


@pytest.mark.parametrize('hits', [{}, {'A': .8}, {'A': .8, 'STALE': 1}])
def test_structured_only_partial_semantic_and_stale_ids(hits):
    instance = agent(hits=hits)
    async def scenario():
        recalled = await instance.run(query='手机', num_items=2)
        ranked = await instance.run(query='手机', candidates=recalled.products, num_items=2, strategy='relevance')
        assert {p.product_id for p in ranked.products} == {'A', 'B'}
        assert {p.product_id: p.score for p in ranked.products} == {p.product_id: p.score for p in recalled.products}
    run(scenario())


def test_semantic_only_ids_require_current_catalog_facts(monkeypatch):
    monkeypatch.setattr(module, 'MOCK_PRODUCTS', [product('A'), product('B')])
    instance = agent(hits={'A': .2, 'B': .9, 'STALE': 1})
    instance.product_query_service.products = []
    result = run(instance.run(query='手机', num_items=2))
    assert result.success and [p.product_id for p in result.products] == ['B', 'A']


def test_duplicate_multiroute_id_is_unique_and_immutable():
    p = product('A', score=46)
    blended = blend_candidates([p, p], {'A': .8}, .4)
    assert len(blended) == 1 and blended[0].score == 78
    assert p.score == 46 and p is not blended[0]


def test_distinct_rule_and_semantic_components_follow_current_formula():
    instance = agent([product('A', 100), product('B', 200)])
    query = '300以内手机'
    rules = ProductRecAgent._filter_and_score(instance.product_query_service.products,
                                              instance._build_search_intent(query, None))
    assert rules[0].score > rules[1].score  # Lower price has the existing budget bonus.
    async def scenario():
        recalled = await instance.run(query=query, num_items=2)
        ranked = await instance.run(query=query, candidates=recalled.products, num_items=2, strategy='relevance')
        assert [p.product_id for p in ranked.products] == ['B', 'A']
        assert [p.score for p in ranked.products] == [p.score for p in recalled.products]
    run(scenario())


def test_brand_constraint_rejects_higher_similarity_wrong_brand():
    products = [product('A'), product('B')]
    products[1].brand = 'Sony'
    instance = agent(products, {'A': .1, 'B': 1})
    async def scenario():
        recalled = await instance.run(query='Apple手机', num_items=2)
        ranked = await instance.run(query='Apple手机', candidates=recalled.products, num_items=2, strategy='relevance')
        assert [p.product_id for p in ranked.products] == ['A']
    run(scenario())


def test_real_inventory_states_zero_unknown_do_not_refill():
    products = [product('A'), product('B')]
    products[1].stock = 0
    class Query:
        async def get_batch_stock_details(self, ids):
            return BatchStockResponse(stocks={'A': 0, 'B': None}, sources={'A': 'redis', 'B': 'unknown'})
    inventory = InventoryAgent()
    inventory.inventory_query_service = Query()
    result = run(inventory.run(products=products))
    assert {pid: state.status for pid, state in result.stock_states.items()} == {'A': 'out_of_stock', 'B': 'unknown'}
    assert select_products(products, [p.model_copy(update={'score': 99}) for p in products],
                           result.available_products, 2) == []


def test_invalid_ranked_score_is_rejected_not_restored_from_candidate():
    p = product('A', score=1)
    with pytest.raises(ValidationError):
        select_products([p], [p.model_copy(update={'score': float('nan')})], {'A'}, 1)


def test_reblending_is_not_cumulative_and_private_attrs_are_not_dumped():
    once = blend_candidates([product('A', score=46)], {'A': .8}, .4)
    twice = blend_candidates(once, {'A': .8}, .4)
    assert once[0].score == twice[0].score == 78
    assert once[0].model_dump().keys() == product('A').model_dump().keys()


@pytest.mark.parametrize('query,expected', [('100以内手机', []), ('300以内手机', ['A']),
                                         ('推荐Apple手机', ['C', 'A']), ('推荐耳机', ['B'])])
def test_current_constraints_override_profile_and_semantic(query, expected):
    products = [product('A'), product('B', 200), product('C', 500)]
    products[1].category = '耳机'
    instance = agent(products, {'A': .1, 'B': 1, 'C': .9})
    profile = UserProfile(user_id='u', preferred_categories=['耳机'], price_range=(5000, 9000))
    async def scenario():
        recalled = await instance.run(query=query, num_items=3)
        ranked = await instance.run(query=query, user_profile=profile, candidates=recalled.products,
                                    num_items=3, strategy='relevance')
        assert [p.product_id for p in ranked.products] == expected
        assert ranked.data['no_matching_products'] == (not expected)
    run(scenario())


@pytest.mark.parametrize('strategy,expected', [('relevance', ['B', 'A']), ('value', ['A', 'B'])])
def test_strategy_order_uses_existing_keys(strategy, expected):
    instance = agent([product('A', 100), product('B', 200)])
    async def scenario():
        recalled = await instance.run(query='手机', num_items=2)
        ranked = await instance.run(query='手机', candidates=recalled.products, num_items=2, strategy=strategy)
        assert [p.product_id for p in ranked.products] == expected
        assert {p.product_id: p.score for p in ranked.products} == {p.product_id: p.score for p in recalled.products}
    run(scenario())


@pytest.mark.parametrize('allowed', [set(), {'A'}])
def test_inventory_disallows_zero_unknown_and_foreign_fill(allowed):
    candidates = [product('A', score=1), product('B'), product('C')]
    ranked = [p.model_copy(update={'score': 99}) for p in candidates]
    result = select_products(candidates, ranked, allowed | {'FOREIGN'}, 3)
    assert {p.product_id for p in result} == allowed
    if result: assert result[0].score == 99


def test_empty_recall_and_optional_llm_path():
    instance = agent(hits={})
    instance.product_query_service.products = []
    assert run(instance.run(query='手机', num_items=2)).products == []
    instance.product_query_service.products = [product('A'), product('B')]
    class LLM:
        calls = 0
        async def ainvoke(self, messages):
            self.calls += 1
            return SimpleNamespace(content='["B", "A"]')
    instance.llm = LLM()
    profile = UserProfile(user_id='u')
    result = run(instance.run(query='', user_profile=profile, num_items=2))
    assert result.success and [p.product_id for p in result.products] == ['B', 'A']
    assert instance.llm.calls == 1


def test_private_scoring_not_in_response_or_openapi():
    instance = agent()
    recalled = run(instance.run(query='手机', num_items=2))
    ranked = run(instance.run(query='手机', candidates=recalled.products, num_items=2, strategy='relevance'))
    final = select_products(recalled.products, ranked.products, {'A', 'B'}, 2)
    result = build_response(inventory_allowed_ids={'A', 'B'}, request_id='r', user_id='u',
                            products=final, agent_results={'product_rec': ranked})
    assert [(p.product_id, p.score) for p in result.products] == [(p.product_id, p.score) for p in ranked.products]
    for output in [result.model_dump(mode='json'), json.loads(result.model_dump_json())]:
        assert output['products'] == output['agent_results']['product_rec']['products']
        assert not {'semantic_score', 'semantic_weight', '_semantic_score', '_semantic_weight'} & output['products'][0].keys()


def test_actual_supervisor_graph_scores_and_inventory_agree(monkeypatch, store):
    import main
    import orchestrator.graph as graph
    client, _ = wire_pipeline(monkeypatch, RecommendationMemory(store))
    rec = agent()
    monkeypatch.setattr(main.supervisor, 'product_rec_agent', rec)
    monkeypatch.setattr(graph, 'product_rec_agent', rec)
    class Inventory:
        async def run(self, products):
            assert all(p.score > 46 for p in products)  # Inventory sees the original hybrid snapshot.
            return InventoryResult(available_products=['A'], stock_states={
                'A': StockState(stock=5, status='confirmed_in_stock', source='redis'),
                'B': StockState(stock=0, status='out_of_stock', source='redis')})
    monkeypatch.setattr(main.supervisor, 'inventory_agent', Inventory())
    monkeypatch.setattr(graph, 'inventory_agent', main.supervisor.inventory_agent)
    replies = []
    for path in ['/api/v1/recommend', '/api/v1/recommend/graph']:
        reply = client.post(path, json={'user_id': 'u', 'scene': '手机', 'num_items': 2})
        assert reply.status_code == 200
        payload = reply.json()
        name = 'product_rec' if path.endswith('recommend') else 'rerank'
        ranked = {p['product_id']: p['score'] for p in payload['agent_results'][name]['products']}
        assert len(payload['products']) == 1 and payload['products'][0]['product_id'] == 'A'
        assert payload['products'][0]['score'] == ranked['A']
        assert payload['agent_results'][name]['data']['rag_used']
        replies.append(payload['products'])
    assert replies[0] == replies[1]
    assert rec.product_query_service.semantic_calls == rec.product_query_service.search_calls == 2
