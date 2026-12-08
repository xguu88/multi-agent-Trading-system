import asyncio
from services.product_query_service import ProductQueryService
from agents.product_rec_agent import ProductRecAgent


def test_mcp_failure_retains_structured_recommendation():
    class Client:
        async def call_tool(self, *args):
            raise ConnectionError('transport failure')
    class Repo:
        async def get_products(self):
            return []
    service = ProductQueryService(Repo(), mcp_client=Client(), mcp_enabled=True)
    assert asyncio.run(service.semantic_search_products('手机')) == {}
    class Source:
        product_repository = None
        async def search_products(self): return []
        async def semantic_search_products(self, *args): return {}
    agent = ProductRecAgent()
    agent.product_query_service = Source()
    result = asyncio.run(agent.run(query='5000以内手机', num_items=3))
    assert result.success and len(result.products) == 3
