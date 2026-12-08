from __future__ import annotations

from typing import Any


def constraint_metrics(products: list[Any], expected: dict) -> dict[str, float]:
    count = len(products)
    category = expected.get("category")
    max_price = expected.get("max_price")
    tags = set(expected.get("any_tags", []))
    category_hits = sum(not category or p.category == category for p in products)
    price_hits = sum(max_price is None or p.price <= max_price for p in products)
    tag_hits = sum(not tags or bool(tags.intersection(p.tags)) for p in products)
    score_hits = sum(p.score > 0 for p in products)
    expected_count = expected.get("top_k", count)
    return {
        "category_accuracy": category_hits / count if count else 0.0,
        "price_constraint_rate": price_hits / count if count else 0.0,
        "tag_match_rate": tag_hits / count if count else 0.0,
        "positive_score_rate": score_hits / count if count else 0.0,
        "precision_at_k": min(count, expected_count) / expected_count if expected_count else 1.0,
    }


def ranking_is_non_increasing(products: list[Any]) -> float:
    return float(all(a.score >= b.score for a, b in zip(products, products[1:])))
