"""Diagnose ProductRec empty results without changing production behavior."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.product_rec_agent import (
    FEATURE_ALIASES,
    MOCK_PRODUCTS,
    SEMANTIC_CANDIDATES,
    ProductRecAgent,
)
from agents.user_profile_agent import UserProfileAgent
from models.schemas import Product, UserProfile


SMOKE_QUERIES = (
    "5000以内手机，拍照好",
    "推荐无线耳机",
    "预算3000以内的商品",
)


def _searchable(product: Product) -> str:
    return " ".join(
        [product.name, product.category, product.brand, *product.tags]
    ).lower()


def _filter_trace(products: list[Product], intent: dict[str, Any]) -> dict[str, Any]:
    category = intent.get("category")
    min_price = intent.get("min_price")
    max_price = intent.get("max_price")
    brand = intent.get("brand")

    after_category = [
        product for product in products
        if not category or product.category == category
    ]
    after_price = [
        product for product in after_category
        if (min_price is None or product.price >= min_price)
        and (max_price is None or product.price <= max_price)
    ]
    after_brand = [
        product for product in after_price
        if not brand or product.brand.lower() == brand.lower()
    ]
    # Query/profile tags are ranking signals, so this stage never removes a
    # product that already satisfies explicit hard constraints.
    after_tags = list(after_brand)

    return {
        "source_candidate_count": len(products),
        "after_category_filter_count": len(after_category),
        "after_price_filter_count": len(after_price),
        "after_tag_filter_count": len(after_tags),
        "after_other_filter_count": len(after_tags),
        "final_candidate_count": len(after_tags),
        "final_candidate_ids": [product.product_id for product in after_tags],
    }


def _intent_view(intent: dict[str, Any]) -> dict[str, Any]:
    return {
        "category": intent.get("category"),
        "min_price": intent.get("min_price"),
        "max_price": intent.get("max_price"),
        "brand": intent.get("brand"),
        "tags": sorted(intent.get("features", set())),
        "profile_categories": sorted(intent.get("profile_categories", set())),
        "profile_price_range": intent.get("profile_price_range"),
        "profile_tags": sorted(intent.get("profile_features", set())),
        "has_hard_constraints": intent.get("has_hard_constraints", False),
        "has_soft_preferences": intent.get("has_soft_preferences", False),
        "has_constraints": intent.get("has_constraints", False),
    }


def _satisfies_hard_constraints(product: Product, intent: dict[str, Any]) -> bool:
    return (
        (not intent.get("category") or product.category == intent["category"])
        and (intent.get("min_price") is None or product.price >= intent["min_price"])
        and (intent.get("max_price") is None or product.price <= intent["max_price"])
        and (not intent.get("brand") or product.brand.lower() == intent["brand"].lower())
    )


async def _source_products(agent: ProductRecAgent) -> tuple[list[Product], int]:
    queried = await agent.product_query_service.search_products()
    source_count = len(queried)
    existing = {product.product_id for product in queried}
    products = list(queried)
    products.extend(
        product.model_copy(deep=True)
        for product in [*MOCK_PRODUCTS, *SEMANTIC_CANDIDATES]
        if product.product_id not in existing
    )
    return products, source_count


async def main(runs: int) -> int:
    profile_agent = UserProfileAgent()
    product_agent = ProductRecAgent()
    products, queried_count = await _source_products(product_agent)
    print(json.dumps({
        "type": "data_source",
        "production_query_result_count": queried_count,
        "mock_product_count": len(MOCK_PRODUCTS),
        "semantic_candidate_count": len(SEMANTIC_CANDIDATES),
        "combined_unique_candidate_count": len(products),
        "combined_product_ids": [product.product_id for product in products],
    }, ensure_ascii=False), flush=True)

    records: list[dict[str, Any]] = []
    try:
        for run_id in range(1, runs + 1):
            profile_result = await profile_agent.run(
                user_id="product-rec-diagnostic",
                context={},
            )
            profile: UserProfile | None = getattr(profile_result, "profile", None)
            profile_view = {
                "success": profile_result.success,
                "error": profile_result.error,
                "segments": [segment.value for segment in profile.segments] if profile else [],
                "preferred_categories": profile.preferred_categories if profile else [],
                "price_range": list(profile.price_range) if profile else None,
                "realtime_tags": profile.real_time_tags if profile else {},
            }

            for query in SMOKE_QUERIES:
                explicit = product_agent._build_search_intent(query, None)
                effective = product_agent._build_search_intent(query, profile)
                trace = _filter_trace(products, effective)
                filtered = product_agent._filter_and_score(products, effective)
                ranked_ids = await product_agent._rerank(profile, filtered, 3, effective)
                id_to_product = {product.product_id: product for product in filtered}
                final_products = [
                    id_to_product[product_id]
                    for product_id in ranked_ids
                    if product_id in id_to_product
                ][:3]
                record = {
                    "type": "run",
                    "run_id": run_id,
                    "query": query,
                    "user_profile": profile_view,
                    "explicit_query_constraints": _intent_view(explicit),
                    "effective_constraints": _intent_view(effective),
                    **trace,
                    "recall_output_count": len(filtered),
                    "rerank_input_count": len(filtered),
                    "rerank_output_count": len(ranked_ids),
                    "final_product_count": len(final_products),
                    "hard_constraints_satisfied": all(
                        _satisfies_hard_constraints(product, explicit)
                        for product in final_products
                    ),
                    "final_products": [
                        {
                            "product_id": product.product_id,
                            "category": product.category,
                            "price": product.price,
                            "tags": product.tags,
                        }
                        for product in final_products
                    ],
                }
                records.append(record)
                print(json.dumps(record, ensure_ascii=False), flush=True)
    finally:
        await product_agent.product_repository.database_service.close()

    for query in SMOKE_QUERIES:
        selected = [record for record in records if record["query"] == query]
        non_empty = sum(record["final_product_count"] > 0 for record in selected)
        stable_explicit = len({
            json.dumps(record["explicit_query_constraints"], sort_keys=True, ensure_ascii=False)
            for record in selected
        }) == 1
        print(json.dumps({
            "type": "summary",
            "query": query,
            "count": len(selected),
            "non_empty_count": non_empty,
            "non_empty_rate": non_empty / len(selected) if selected else 0,
            "hard_constraint_accuracy": (
                sum(record["hard_constraints_satisfied"] for record in selected) / len(selected)
                if selected else 0
            ),
            "explicit_constraints_stable": stable_explicit,
            "effective_constraint_variants": len({
                json.dumps(record["effective_constraints"], sort_keys=True, ensure_ascii=False)
                for record in selected
            }),
        }, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=10)
    args = parser.parse_args()
    raise SystemExit(asyncio.run(main(max(10, args.runs))))
