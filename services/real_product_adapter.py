"""Authoritative product metadata adapter; no fallback catalog or copied rules."""
from services.product_repository import ProductRepository
from services.workflow_runtime_factory import _QueriedProductPort, WorkflowRuntimeError


class _DatabaseProductQuery:
    def __init__(self, database):
        self.database = database
        self.products = None

    async def search_products(self, category=None, max_price=None):
        # Read the authoritative service directly: Repository.get_products has a
        # MOCK fallback and ProductQueryService may mask failures as empty lists.
        # All filtering/ranking is delegated by the existing Catalog Agent port.
        if self.products is None:
            rows = await self.database.get_all_products()
            self.products = [ProductRepository._to_product(row) for row in rows]
        return list(self.products)


class RealProductAdapter:
    """Agent port over existing DatabaseService -> Retrieval -> Ranking.

    The caller owns the DB connection and lifecycle. Intent is request-local;
    direct Agent.run calls outside Runtime scope fail rather than guessing it.
    """
    def __init__(self, database, ranking=None):
        if not callable(getattr(database, 'get_all_products', None)):
            raise WorkflowRuntimeError('PRODUCT_DEPENDENCY_INVALID', 'FACTORY',
                                       cause_code='GET_ALL_PRODUCTS_REQUIRED')
        self.database, self.ranking = database, ranking

    async def run(self, **kwargs):
        # Snapshot lifetime is one request, not a cross-user/process cache.
        return await _QueriedProductPort(_DatabaseProductQuery(self.database), self.ranking).run(**kwargs)
