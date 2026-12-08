"""Exact local metadata filtering + optional injected Workflow product port.

No Parser/Planner copy, embeddings, inventory claim or production wiring.
Filtering retains file order; the optional port delegates ranking to its service.
All positive features are required, negative ones excluded.
"""
from typing import Callable

from pydantic import ValidationError

from models.planner_schema import validate_intent
from models.query_intent_schema import ValidatedUserIntent
from models.schemas import Product, ProductRecResult
from services.product_catalog_adapter import ProductCatalogAdapter, CatalogProduct


class ProductRetrievalError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


class ProductRetrievalService:
    def __init__(self, catalog: ProductCatalogAdapter):
        self.catalog = catalog

    def search_products(self, intent: ValidatedUserIntent) -> list[CatalogProduct]:
        try:
            intent = validate_intent(intent)
        except (ValidationError, ValueError, TypeError) as exc:
            raise ProductRetrievalError('CATALOG_INVALID_INTENT') from exc
        if intent.needs_clarification:
            raise ProductRetrievalError('CATALOG_NEEDS_CLARIFICATION')
        brands = {b.casefold() for b in intent.brands}
        excluded = {b.casefold() for b in intent.excluded_brands}
        required = {f.casefold() for f in intent.positive_features}
        negative = {f.casefold() for f in intent.negative_features}
        if intent.occasion is not None: required.add(intent.occasion.casefold())
        candidates = []
        for product in self.catalog.list_products():
            features = {f.casefold() for f in product.features}
            if ((intent.categories and product.category not in intent.categories)
                or (brands and product.brand.casefold() not in brands)
                or product.brand.casefold() in excluded
                or (intent.price_min is not None and product.price < intent.price_min)
                or (intent.price_max is not None and product.price > intent.price_max)
                or not required <= features or negative & features):
                continue
            candidates.append(product)
        return candidates


class CatalogProductAgentPort:
    """Additional DI path only: caller provides request-scoped validated intent.

    It is a data port, not a rewrite of ProductRecAgent. No query reparsing or
    stock invention. Optional ranking is delegated, never implemented here.
    """
    def __init__(self, retrieval: ProductRetrievalService, intent_reader: Callable[[], ValidatedUserIntent], ranking=None):
        self.retrieval, self.intent_reader = retrieval, intent_reader
        self.ranking = ranking

    async def run(self, *, query, user_profile, num_items, strategy):
        if type(num_items) is not int or not 1 <= num_items <= 20:
            raise ProductRetrievalError('CATALOG_INVALID_LIMIT')
        if strategy not in (None, 'relevance') or user_profile is not None:
            raise ProductRetrievalError('CATALOG_RANKING_OR_PROFILE_UNSUPPORTED')
        intent = self.intent_reader()
        if not isinstance(intent, ValidatedUserIntent) or query != intent.effective_query:
            raise ProductRetrievalError('CATALOG_INTENT_QUERY_MISMATCH')
        candidates = self.retrieval.search_products(intent)
        if self.ranking is not None:
            candidates = self.ranking.rank(intent, candidates)
        candidates = candidates[:num_items]
        products = [Product(product_id=p.id, name=p.name, category=p.category, brand=p.brand,
            price=p.price, tags=list(p.features), description=p.description,
            score=self.ranking.score(intent, p) if self.ranking is not None else 0) for p in candidates]
        # Product.stock remains its default 0: catalog supplies NO stock evidence.
        return ProductRecResult(products=products, recall_strategy=(
            'local_catalog_ranked' if self.ranking is not None else 'local_catalog_file_order'))
