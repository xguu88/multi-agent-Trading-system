"""Blend only already hard-filtered current products; vector IDs cannot add facts."""
import time
from pydantic import PrivateAttr
from models.schemas import Product


class HybridProduct(Product):
    """Request-local scoring provenance; private attrs never enter public JSON."""
    _semantic_score: float = PrivateAttr(default=0.0)
    _semantic_weight: float = PrivateAttr(default=0.0)


def semantic_contribution(product):
    return (100 * product._semantic_weight * product._semantic_score
            if isinstance(product, HybridProduct) else 0.0)


def copy_candidate(product):
    """Revalidate catalog facts and copy only our controlled private provenance."""
    validated = Product.model_validate(product.model_dump())
    if not isinstance(product, HybridProduct):
        return validated
    copied = HybridProduct(**validated.model_dump())
    copied._semantic_score = product._semantic_score
    copied._semantic_weight = product._semantic_weight
    return copied


def score_with_semantics(product, rule_score):
    # Recompute current query/profile rules; do NOT add the old composite score.
    return round(rule_score + semantic_contribution(product), 4)


def blend_candidates(products, similarities, weight, timings=None):
    if not 0 <= weight <= 1:
        raise ValueError("semantic weight must be within [0, 1]")
    start = time.perf_counter()
    unique = {p.product_id: p for p in products}
    # Existing rule scores use a ~100 point scale. Apply the same scale to
    # cosine similarity so the configurable coefficient is interpretable.
    blended = []
    for product in unique.values():
        item = HybridProduct(**product.model_dump())
        # Replacing semantic provenance is idempotent, not cumulative blending.
        rule_score = product.score - semantic_contribution(product)
        item._semantic_score = similarities.get(product.product_id, 0.0)
        item._semantic_weight = weight
        item.score = score_with_semantics(item, rule_score)
        blended.append(item)
    merged = time.perf_counter()
    ranked = sorted(blended, key=lambda p: (-p.score, p.price, p.product_id))
    if timings is not None:
        timings.update(merge_ms=(merged-start)*1000,
                       rerank_ms=(time.perf_counter()-merged)*1000)
    return ranked
