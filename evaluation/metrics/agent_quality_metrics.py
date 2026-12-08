from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def profile_quality(profile: Any, expected: Mapping[str, Any], evidence_terms: Sequence[str]) -> dict[str, float]:
    schema = float(profile is not None and bool(profile.user_id) and isinstance(profile.preferred_categories, list))
    comparable = 0
    correct = 0
    if "preferred_categories" in expected:
        comparable += 1
        correct += set(profile.preferred_categories) == set(expected["preferred_categories"])
    if expected.get("price_range") is not None:
        comparable += 1
        correct += list(profile.price_range) == list(expected["price_range"])
    # A null ground truth explicitly means the field is not deterministically
    # judgeable from the behavior fixture. It is AMBIGUOUS, not automatically
    # correct or incorrect, and is excluded from the denominator.
    if "real_time_tags" in expected:
        comparable += 1
        correct += all(profile.real_time_tags.get(k) == v for k, v in expected["real_time_tags"].items())
    produced = [str(value) for value in profile.preferred_categories]
    evidence = [term.lower() for term in evidence_terms]
    supported = sum(any(value.lower() in term or term in value.lower() for term in evidence) for value in produced)
    support_rate = supported / len(produced) if produced else 1.0
    return {
        "schema_accuracy": schema,
        "field_accuracy": correct / comparable if comparable else 1.0,
        "evidence_support_rate": support_rate,
        "unsupported_inference_rate": 1.0 - support_rate,
        "ambiguous_field_count": float(sum(expected.get(key) is None for key in ("price_range",) if key in expected)),
        "evaluated_evidence_field_count": float(len(produced)),
    }


def marketing_factual_quality(copies: Sequence[Mapping[str, str]], products: Sequence[Any]) -> dict[str, float]:
    by_id = {product.product_id: product for product in products}
    schema_hits = sum(isinstance(item.get("product_id"), str) and isinstance(item.get("copy"), str) for item in copies)
    valid_ids = sum(item.get("product_id") in by_id for item in copies)
    unsupported = 0
    known_names = {p.name for p in products}
    known_brands = {p.brand for p in products if p.brand}
    known_prices = {str(int(p.price)) if float(p.price).is_integer() else str(p.price) for p in products}
    for item in copies:
        product = by_id.get(item.get("product_id"))
        text = item.get("copy", "")
        if product is None:
            unsupported += 1
            continue
        wrong_name = any(name in text and name != product.name for name in known_names)
        wrong_brand = any(brand in text and brand != product.brand for brand in known_brands)
        wrong_price = any(price in text and price not in {str(int(product.price)), str(product.price)} for price in known_prices)
        unsupported += int(wrong_name or wrong_brand or wrong_price)
    count = len(products)
    return {
        "schema_accuracy": schema_hits / len(copies) if copies else float(not products),
        "product_name_accuracy": valid_ids / len(copies) if copies else float(not products),
        "completion_rate": len({item.get('product_id') for item in copies if item.get('product_id') in by_id}) / count if count else 1.0,
        "factual_accuracy": 1.0 - unsupported / len(copies) if copies else float(not products),
        "unsupported_fact_rate": unsupported / len(copies) if copies else 0.0,
    }
