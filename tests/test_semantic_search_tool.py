import asyncio
from mcp_server.product_tools import semantic_search_products


def test_semantic_tool_delegates():
    class Service:
        async def semantic_search(self, query, top_k):
            assert (query, top_k) == ('出差', 3)
            return {'hits': [{'product_id': 'P007', 'similarity': .8}]}
    assert asyncio.run(semantic_search_products('出差', 3, Service()))['hits'][0]['product_id'] == 'P007'


def test_semantic_tool_embedding_failure_is_degraded():
    class Service:
        async def semantic_search(self, *args):
            raise RuntimeError('embedding unavailable')
    assert asyncio.run(semantic_search_products('出差', service=Service()))['degraded'] is True
