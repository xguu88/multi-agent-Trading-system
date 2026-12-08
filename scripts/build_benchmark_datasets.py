"""Build the immutable benchmark_v1 datasets from explicit rules and catalog data."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.product_rec_agent import MOCK_PRODUCTS, SEMANTIC_CANDIDATES

VERSION = "benchmark_v1"
OUT = ROOT / "evaluation" / "datasets"
CREATED_AT = "2026-09-01T00:00:00+00:00"


def write(name: str, cases: list[dict[str, Any]], source: str, extra: dict[str, Any] | None = None) -> None:
    metadata = {
        "version": VERSION,
        "created_at": CREATED_AT,
        "case_count": len(cases),
        "ground_truth_source": source,
        **(extra or {}),
    }
    (OUT / name).write_text(
        json.dumps({"metadata": metadata, "cases": cases}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def recommendation_cases() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    products = [p.model_dump(mode="json") for p in [*MOCK_PRODUCTS, *SEMANTIC_CANDIDATES]]
    snapshot = json.dumps(products, ensure_ascii=False, sort_keys=True).encode()
    specs: list[tuple[str, dict[str, Any], list[str]]] = []
    categories = ["手机", "耳机", "平板", "配件", "笔记本", "显示器", "存储", "穿戴", "无人机", "游戏机"]
    budgets = {"手机": [4500, 6000, 8000], "耳机": [1900, 2500, 3000], "平板": [2500, 5000], "配件": [150, 400, 800], "笔记本": [7000], "显示器": [3500], "存储": [1200], "穿戴": [6000], "无人机": [5000], "游戏机": [2500]}
    for category in categories:
        specs.append((f"推荐{category}", {"category": category}, []))
        for budget in budgets[category]:
            specs.append((f"{budget}以内{category}", {"category": category, "max_price": budget}, []))
    for budget in (4300, 4500, 5000, 6000, 8000):
        specs.append((f"{budget}以内手机，拍照好", {"category": "手机", "max_price": budget}, ["拍照", "影像", "人像", "长焦", "徕卡"]))
    brands = [("Apple", "手机"), ("华为", "手机"), ("小米", "手机"), ("Sony", "耳机"), ("Apple", "耳机"), ("小米", "平板"), ("Apple", "平板"), ("Anker", "配件"), ("罗技", "配件"), ("绿联", "配件"), ("大疆", "无人机"), ("Nintendo", "游戏机")]
    for brand, category in brands:
        specs.append((f"推荐{brand}{category}", {"category": category, "brand": brand}, []))
    minimums = [("5000以上手机", {"category": "手机", "min_price": 5000}), ("2000以上耳机", {"category": "耳机", "min_price": 2000}), ("3000以上平板", {"category": "平板", "min_price": 3000}), ("500以上配件", {"category": "配件", "min_price": 500}), ("3000以上显示器", {"category": "显示器", "min_price": 3000})]
    specs.extend((query, constraints, []) for query, constraints in minimums)
    no_match = [
        ("100以内手机", {"category": "手机", "max_price": 100}),
        ("1000以内耳机", {"category": "耳机", "max_price": 1000}),
        ("1000以内平板", {"category": "平板", "max_price": 1000}),
        ("100以内配件", {"category": "配件", "max_price": 100}),
        ("1000以内笔记本", {"category": "笔记本", "max_price": 1000}),
        ("1000以内显示器", {"category": "显示器", "max_price": 1000}),
        ("1000以内穿戴", {"category": "穿戴", "max_price": 1000}),
        ("1000以内无人机", {"category": "无人机", "max_price": 1000}),
        ("1000以内游戏机", {"category": "游戏机", "max_price": 1000}),
        ("9000以上手机", {"category": "手机", "min_price": 9000}),
    ]
    specs.extend((query, constraints, []) for query, constraints in no_match)
    while len(specs) < 70:
        index = len(specs)
        category = categories[index % len(categories)]
        specs.append((f"请帮我推荐{category}，编号{index}", {"category": category}, []))

    cases = []
    for index, (query, constraints, semantic_terms) in enumerate(specs[:70], 1):
        eligible = []
        relevance = {}
        for product in products:
            if constraints.get("category") and product["category"] != constraints["category"]: continue
            if constraints.get("brand") and product["brand"].lower() != constraints["brand"].lower(): continue
            if constraints.get("min_price") is not None and product["price"] < constraints["min_price"]: continue
            if constraints.get("max_price") is not None and product["price"] > constraints["max_price"]: continue
            eligible.append(product["product_id"])
            searchable = " ".join([product["name"], product["brand"], *product["tags"]])
            relevance[product["product_id"]] = 3 if semantic_terms and any(term in searchable for term in semantic_terms) else 2
        cases.append({
            "id": f"rec_{index:03d}", "query": query, "top_k": 5,
            "hard_constraints": constraints, "semantic_terms": semantic_terms,
            "relevant_product_ids": eligible, "relevance": relevance,
            "expected_no_match": not eligible,
        })
    return cases, {"catalog_size": len(products), "catalog_sha256": hashlib.sha256(snapshot).hexdigest(), "catalog_snapshot": products}


def profile_cases() -> list[dict[str, Any]]:
    categories = ["手机", "耳机", "平板", "配件", "笔记本", "显示器", "存储"]
    cases = []
    for index in range(35):
        category = categories[index % len(categories)]
        context = {"recent_views": [category, category], "recent_purchases": [], "view_count_7d": 4 + index, "purchase_count_30d": 0, "avg_order_amount": 0, "active_hours": [20]}
        cases.append({"id": f"profile_{index + 1:03d}", "user_id": f"bench-profile-{index + 1}", "context": context, "expected": {"preferred_categories": [category], "price_range": None}, "evidence_terms": [category], "must_not_infer": ["专业摄影用户", "高收入用户"]})
    return cases


def tool_cases() -> list[dict[str, Any]]:
    cases = []
    templates = []
    for index in range(8): templates.append((f"健康检查 {index}", "health_check", {}))
    for index in range(8): templates.append((f"查询P{index + 1:03d}库存", "get_inventory_stock", {"product_id": f"P{index + 1:03d}"}))
    for index in range(8): templates.append((f"查询P{index + 1:03d}和P{index + 2:03d}库存", "get_inventory_batch_stock", {"product_ids": [f"P{index + 1:03d}", f"P{index + 2:03d}"]}))
    categories = ["手机", "耳机", "平板", "手机", "耳机", "平板", "手机", "耳机"]
    for index, category in enumerate(categories): templates.append((f"搜索{3000 + index * 500}以内{category}", "search_products", {"category": category, "max_price": float(3000 + index * 500)}))
    for index in range(8): templates.append((f"购买 {index % 3 + 1} 个P{index + 1:03d}", "place_order", {"user_id": "eval-user", "product_id": f"P{index + 1:03d}", "quantity": index % 3 + 1}))
    for index, (query, tool, arguments) in enumerate(templates, 1): cases.append({"id": f"tool_{index:03d}", "query": query, "expected_tool": tool, "expected_arguments": arguments})
    return cases


def inventory_cases() -> list[dict[str, Any]]:
    cases = []
    for index in range(5):
        ids = [f"P{index + 1:03d}", f"P{index + 2:03d}"]
        values = {ids[0]: index * 10, ids[1]: index * 10 + 1}
        cases.append({"id": f"inventory_{len(cases)+1:03d}", "product_ids": ids, "mcp_response": {"stocks": values}, "expected": values, "path": "mcp"})
    for index in range(5):
        ids = [f"P{index + 6:03d}"]
        values = {ids[0]: 100 + index}
        cases.append({"id": f"inventory_{len(cases)+1:03d}", "product_ids": ids, "mcp_failure": True, "redis_response": values, "expected": values, "path": "redis_fallback"})
    for index in range(5):
        ids = [f"P{index + 11:03d}", "MISSING"]
        values = {ids[0]: 200 + index, "MISSING": None}
        cases.append({"id": f"inventory_{len(cases)+1:03d}", "product_ids": ids, "mcp_response": {"stocks": values}, "expected": values, "path": "partial_miss"})
    for index in range(5):
        ids = [f"P{index + 1:03d}"]
        cases.append({"id": f"inventory_{len(cases)+1:03d}", "product_ids": ids, "mcp_failure": True, "redis_failure": True, "expected": None, "path": "unavailable"})
    return cases


def order_cases() -> list[dict[str, Any]]:
    cases = []
    for index in range(6): cases.append({"id": f"order_{len(cases)+1:03d}", "initial_stock": 10, "quantity": index % 3 + 1, "expected_status": "SUCCESS", "expected_stock": 10 - (index % 3 + 1), "kind": "success"})
    for quantity in (2, 3, 5): cases.append({"id": f"order_{len(cases)+1:03d}", "initial_stock": 1, "quantity": quantity, "expected_status": "FAILED", "expected_error": "库存不足", "expected_stock": 1, "kind": "insufficient"})
    for quantity in (0, -1): cases.append({"id": f"order_{len(cases)+1:03d}", "initial_stock": 5, "quantity": quantity, "expected_status": "FAILED", "expected_stock": 5, "kind": "invalid"})
    for index in range(3): cases.append({"id": f"order_{len(cases)+1:03d}", "seed_product": False, "product_id": "UNKNOWN", "initial_stock": 0, "quantity": 1, "expected_status": "FAILED", "expected_error": "商品不存在", "kind": "missing"})
    for index in range(3): cases.append({"id": f"order_{len(cases)+1:03d}", "initial_stock": 5, "quantity": 1, "redis_failure": True, "expected_status": "FAILED", "expected_stock": 5, "kind": "rollback"})
    for stock, concurrency in ((1, 2), (2, 4), (3, 5)):
        cases.append({"id": f"order_{len(cases)+1:03d}", "initial_stock": stock, "quantity": 1, "concurrency": concurrency, "expected_success_count": stock, "expected_stock": 0, "kind": "oversell"})
    while len(cases) < 20: cases.append({"id": f"order_{len(cases)+1:03d}", "initial_stock": 2, "quantity": 1, "expected_status": "SUCCESS", "expected_stock": 1, "kind": "success"})
    return cases


def marketing_cases() -> list[dict[str, Any]]:
    products = [p.model_dump(mode="json") for p in [*MOCK_PRODUCTS, *SEMANTIC_CANDIDATES]]
    segments = ["new_user", "active", "high_value", "price_sensitive", "churn_risk"]
    return [{"id": f"marketing_{index+1:03d}", "segment": segments[index % 5], "product_ids": [products[index % len(products)]["product_id"], products[(index + 1) % len(products)]["product_id"]]} for index in range(30)]


def robustness_cases() -> list[dict[str, Any]]:
    scenarios = ["401", "403", "400", "429", "429_recover", "500", "500_recover", "502", "503", "504", "connect_timeout", "read_timeout", "connection_reset", "normal", "normal_slow_2", "mcp_failure", "redis_failure", "mcp_redis_failure", "missing_key", "partial_miss"]
    return [{"id": f"robustness_{index+1:03d}", "scenario": scenario} for index, scenario in enumerate(scenarios)]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rec, rec_meta = recommendation_cases()
    datasets = {
        "recommendation_benchmark.json": (rec, "Product catalog snapshot + explicit category/price/brand rules", rec_meta),
        "user_profile_benchmark.json": (profile_cases(), "Hand-authored observable-behavior evidence cases", None),
        "tool_call_benchmark.json": (tool_cases(), "Deterministic supported-tool intent grammar", None),
        "inventory_benchmark.json": (inventory_cases(), "Isolated MCP/Redis fixtures", None),
        "order_benchmark.json": (order_cases(), "Temporary SQLite and fake Redis transaction fixtures", None),
        "marketing_benchmark.json": (marketing_cases(), "Product catalog snapshot and deterministic fact checks", {"catalog_sha256": rec_meta["catalog_sha256"]}),
        "robustness_benchmark.json": (robustness_cases(), "MockTransport and isolated service fault injection", None),
    }
    for filename, (cases, source, extra) in datasets.items(): write(filename, cases, source, extra)
    print(json.dumps({name: len(value[0]) for name, value in datasets.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
