"""
Supervisor编排器 — 并行分发 + 聚合模式

                    ┌──────────────┐
                    │  Supervisor   │
                    └──────┬───────┘
           ┌───────┬───────┼───────┬────────┐
           ▼       ▼       ▼       ▼        │
      UserProfile  ProdRec  MktCopy  Inventory │
           │       │       │       │        │
           └───────┴───────┴───────┘        │
                    │                        │
                    ▼                        │
               Aggregator ◄─────────────────┘
                    │
                    ▼
              A/B Test Engine
"""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any

import structlog

from agents import (
    InventoryAgent,
    MarketingCopyAgent,
    ProductRecAgent,
    UserProfileAgent,
)
from models.schemas import (
    Product,
    RecommendationRequest,
    RecommendationResponse,
    UserProfile,
)
from services.ab_test import ABTestEngine
from services.recommendation_validation import build_response, select_products
from services.recommendation_memory import get_recommendation_memory

logger = structlog.get_logger()


class SupervisorOrchestrator:
    """Coordinates four agents in parallel-then-aggregate pattern."""

    def __init__(self, ab_engine: ABTestEngine | None = None, memory_runtime=None):
        self.user_profile_agent = UserProfileAgent()#获取用户对象
        self.product_rec_agent = ProductRecAgent()#商品召回、重排序
        self.marketing_copy_agent = MarketingCopyAgent()#库存校验，过滤掉无货商品
        self.inventory_agent = InventoryAgent()#生成营销文案
        if ab_engine is not None:
            logger.warning("experiment.legacy_engine_ignored", replacement="persistent_memory_runtime")
        self.memory_runtime = memory_runtime

    async def recommend(self, request: RecommendationRequest) -> RecommendationResponse:
        request_id = str(uuid.uuid4())
        start = time.perf_counter()

        logger.info(
            "supervisor.start",
            request_id=request_id,
            query_chars=len(request.scene),
        )

        runtime = self.memory_runtime or get_recommendation_memory()
        prepared = await runtime.prepare(request.user_id, request.session_id, request.scene,
                                         request.context, request_id)
        self.user_profile_agent.feature_store = runtime.features
        experiment = prepared["strategy"]

        # Phase 1: parallel — user profile + product recall
        #并行执行，用户画像+商品粗召回
        profile_result, rec_result = await asyncio.gather(#并发执行两个异步任务
            self.user_profile_agent.run(
                user_id=request.user_id,
                context=prepared["context"],
            ),

            self.product_rec_agent.run(
                user_profile=None,
                num_items=request.num_items * 2,
                query=prepared["query"],
            ),
        )

        user_profile: UserProfile | None = getattr(profile_result, "profile", None)#如果agent返回对象没有该属性
        raw_products: list[Product] = getattr(rec_result, "products", [])#拿着粗召回原始对象商品列表

        # Phase 2: parallel — re-rank with profile + inventory check + copy generation
        #现在拿到了用户画像，把粗召回商品，根据用户偏好做重排；输出排好序的商品。
        rerank_task = self.product_rec_agent.run(
            user_profile=user_profile,
            num_items=len(raw_products) or request.num_items,
            query=prepared["query"],
            candidates=raw_products,
            strategy=experiment.strategy,
        )
#拿粗召回的原始商品列表，批量查库存，返回哪些 product_id 是有货的。
        inventory_task = self.inventory_agent.run(products=raw_products)

        rerank_result, inventory_result = await asyncio.gather(
            rerank_task, inventory_task
        )#并行操作

        ranked_products: list[Product] = getattr(rerank_result, "products", raw_products)

#重排之后的商品列表；如果重排 Agent 异常，就回退用原始粗召回商品。
        available_ids = set(getattr(inventory_result, "available_products", []))

        final_products = select_products(raw_products, ranked_products, available_ids, request.num_items)

        # Phase 3: marketing copy generation with final product list
        #生成营销文案
        copy_result = await self.marketing_copy_agent.run(
            user_profile=user_profile,
            products=final_products,
        )
        copies = getattr(copy_result, "copies", [])

        total_latency = (time.perf_counter() - start) * 1000

        logger.info(
            "supervisor.complete",
            request_id=request_id,
            total_latency_ms=round(total_latency, 1),
            product_count=len(final_products),
            copy_count=len(copies),
        )

        response = build_response(
            inventory_allowed_ids=available_ids,
            request_id=request_id,
            user_id=request.user_id,
            products=final_products,
            marketing_copies=copies,
            experiment_group=experiment.group,
            memory=prepared["memory"], experiment=prepared["strategy"],
            agent_results={
                "user_profile": profile_result,
                "product_rec": rerank_result,
                "marketing_copy": copy_result,
                "inventory": inventory_result,
            },
            total_latency_ms=total_latency,
        )
        # Validate the response BEFORE recording any valid exposure.
        response.memory, response.experiment = await runtime.complete(
            prepared, request.user_id, request.session_id, final_products, rerank_result, profile_result)
        response.total_latency_ms = (time.perf_counter() - start) * 1000
        return response
