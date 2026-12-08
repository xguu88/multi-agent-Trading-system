"""Shared selection and final validation for Supervisor and LangGraph."""
from models.schemas import Product, RecommendationResponse


def select_products(candidates, ranked, available_ids, limit):
    candidate_map = {p.product_id: p for p in candidates}
    allowed = set(candidate_map) & set(available_ids)
    selected = []
    seen = set()
    # Fill only from the SAME already inventory-checked candidate set.
    for product in [*ranked, *candidates]:
        pid = product.product_id
        if pid in allowed and pid not in seen:
            # Candidate identity/facts remain authoritative; only the validated
            # ranking score is projected. Never restore a stale candidate score
            # or accept a ranker's modified price/stock as new catalog facts.
            payload = candidate_map[pid].model_dump()
            payload["score"] = product.score
            selected.append(Product.model_validate(payload))
            seen.add(pid)
        if len(selected) >= limit:
            break
    return selected


def build_response(*, inventory_allowed_ids, **payload):
    return RecommendationResponse.model_validate(
        payload, context={"inventory_allowed_ids": set(inventory_allowed_ids)})
