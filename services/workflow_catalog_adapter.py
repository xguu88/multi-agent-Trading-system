"""Request-local Catalog DI port; stock remains explicitly simulated.

Catalog metadata never supplies inventory evidence. This isolated HTTP demo
retains the existing demo inventory port, with a separate synthetic stock
snapshot, and never claims live inventory or connects a production service.
"""
from services.product_catalog_adapter import ProductCatalogAdapter
from services.product_retrieval_service import CatalogProductAgentPort, ProductRetrievalService
from services.product_ranking_service import ProductRankingService
from services.workflow_response_guard import record_ranked_candidates


class WorkflowCatalogAgentAdapter:
    def __init__(self, intent_reader, retrieval=None, ranking=None, *, enable_ranking=True):
        if type(enable_ranking) is not bool:
            raise ValueError('WORKFLOW_RANKING_FLAG_INVALID')
        self.intent_reader = intent_reader
        self.retrieval = retrieval
        self.ranking = (ranking if ranking is not None else ProductRankingService()) if enable_ranking else None

    async def run(self, **kwargs):
        # Lazy load: malformed/missing catalog fails at the Agent boundary;
        # there is deliberately no silent fallback to Demo product metadata.
        retrieval = self.retrieval
        if retrieval is None:
            retrieval = ProductRetrievalService(ProductCatalogAdapter())
        result = await CatalogProductAgentPort(retrieval, self.intent_reader, self.ranking).run(**kwargs)
        record_ranked_candidates(result.products)
        return result.model_copy(update={
            'degraded': True,
            'products': [p.model_copy(update={'stock': 2}) for p in result.products],
        })
