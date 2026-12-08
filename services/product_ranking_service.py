"""Deterministic Catalog ranking only; no filtering, generation or external I/O.

Weights: feature coverage .4, budget proximity .3, category .2, metadata
completeness .1. Completeness is NOT merchant quality/rating evidence.
Unspecified feature/price/category gets neutral .5, not fabricated preference.
"""
from pydantic import ValidationError

from models.planner_schema import validate_intent
from services.product_catalog_adapter import CatalogProduct


class ProductRankingError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


class ProductRankingService:
    @staticmethod
    def _intent(intent):
        try:
            value = validate_intent(intent)
        except (ValidationError, ValueError, TypeError) as exc:
            raise ProductRankingError('RANKING_INVALID_INTENT') from exc
        if value.needs_clarification:
            raise ProductRankingError('RANKING_NEEDS_CLARIFICATION')
        return value

    @staticmethod
    def _product(product):
        try:
            # Revalidate even model_copy/model_construct-created instances.
            value = product.model_dump() if isinstance(product, CatalogProduct) else product
            return CatalogProduct.model_validate(value)
        except ValidationError as exc:
            raise ProductRankingError('RANKING_INVALID_PRODUCT') from exc

    @staticmethod
    def _score(intent, product):
        desired = {f.casefold() for f in intent.positive_features}
        if intent.occasion is not None:
            desired.add(intent.occasion.casefold())
        features = {f.casefold() for f in product.features}
        feature = len(desired & features) / len(desired) if desired else .5
        low, high, price = intent.price_min, intent.price_max, product.price
        if low is not None and high is not None:
            midpoint = low / 2 + high / 2
            half_width = high / 2 - low / 2
            budget = max(0., 1 - abs(price - midpoint) / half_width) if half_width else float(price == low)
        elif high is not None:
            # Upper-bound-only: closeness to available budget, not price/quality.
            budget = price / high if high and price <= high else float(price == high)
        elif low is not None:
            budget = low / price if price and price >= low else float(price == low)
        else:
            budget = .5
        category = float(product.category in intent.categories) if intent.categories else .5
        completeness = sum(bool(value) for value in (
            product.name, product.brand, product.description, product.features)) / 4
        return .4 * feature + .3 * budget + .2 * category + .1 * completeness

    def score(self, intent, product) -> float:
        return self._score(self._intent(intent), self._product(product))

    def rank(self, intent, candidates) -> list[CatalogProduct]:
        intent = self._intent(intent)
        if not isinstance(candidates, list) or len(candidates) > 2000:
            raise ProductRankingError('RANKING_INVALID_CANDIDATES')
        products = [self._product(product) for product in candidates]
        if len({product.id for product in products}) != len(products):
            raise ProductRankingError('RANKING_DUPLICATE_ID')
        # Python stable sort preserves retrieval order for exact ties.
        return sorted(products, key=lambda product: self._score(intent, product), reverse=True)
