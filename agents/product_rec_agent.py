"""
商品推荐Agent
- 召回层：协同过滤 + 向量检索(Milvus) + 热度/新品策略
- 排序层：LLM重排 + 特征交叉(用户画像 x 商品属性)
- 多样性控制：类目打散、卖家去重、新品加权
"""

from __future__ import annotations

import json
import random
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from config import get_settings
from models.schemas import AgentResult, Product, ProductRecResult, UserProfile
from services.database import DatabaseService
from services.mcp_client import get_shared_mcp_client
from services.product_query_service import ProductQueryService
from services.product_repository import ProductRepository
from services.hybrid_retrieval import HybridProduct, copy_candidate, score_with_semantics

from .base_agent import BaseAgent
from pydantic import StrictStr, TypeAdapter
from services.llm_validation import OutputError, generate_validated, parse_json

RERANK_PROMPT = """你是电商推荐排序专家。根据用户画像和候选商品,重新排序并选出最优的{num_items}个商品。

用户画像:
{user_profile}

候选商品:
{candidates}

排序原则:
1. 用户偏好类目优先
2. 价格在用户可接受范围内
3. 保证类目多样性(相邻商品尽量不同类目)
4. 新品适当加权

请输出商品ID列表(JSON数组),按推荐优先级排序:
["product_id_1", "product_id_2", ...]

只输出JSON数组,不要其他内容。"""

MOCK_PRODUCTS = [
    Product(product_id="P001", name="iPhone 16 Pro", category="手机", price=7999, brand="Apple", seller_id="S01", stock=500, tags=["旗舰", "新品"]),
    Product(product_id="P002", name="华为 Mate 70", category="手机", price=5999, brand="华为", seller_id="S02", stock=300, tags=["旗舰", "国产"]),
    Product(product_id="P003", name="AirPods Pro 3", category="耳机", price=1899, brand="Apple", seller_id="S01", stock=1000, tags=["降噪", "无线"]),
    Product(product_id="P004", name="Sony WH-1000XM6", category="耳机", price=2499, brand="Sony", seller_id="S03", stock=200, tags=["头戴", "降噪"]),
    Product(product_id="P005", name="iPad Air M3", category="平板", price=4799, brand="Apple", seller_id="S01", stock=400, tags=["学习", "办公"]),
    Product(product_id="P006", name="小米平板7 Pro", category="平板", price=2499, brand="小米", seller_id="S04", stock=600, tags=["性价比", "娱乐"]),
    Product(product_id="P007", name="Anker 140W充电器", category="配件", price=399, brand="Anker", seller_id="S05", stock=2000, tags=["快充", "便携"]),
    Product(product_id="P008", name="机械革命极光X", category="笔记本", price=6999, brand="机械革命", seller_id="S06", stock=150, tags=["游戏", "高性能"]),
    Product(product_id="P009", name="戴尔U2724D显示器", category="显示器", price=3299, brand="Dell", seller_id="S07", stock=80, tags=["4K", "办公"]),
    Product(product_id="P010", name="罗技MX Master 3S", category="配件", price=749, brand="罗技", seller_id="S08", stock=500, tags=["无线", "办公"]),
    Product(product_id="P011", name="三星980 Pro 2TB", category="存储", price=1199, brand="三星", seller_id="S09", stock=300, tags=["SSD", "高速"]),
    Product(product_id="P012", name="绿联氮化镓65W", category="配件", price=129, brand="绿联", seller_id="S10", stock=5000, tags=["快充", "性价比"]),
    Product(product_id="P013", name="Apple Watch Ultra 3", category="穿戴", price=5999, brand="Apple", seller_id="S01", stock=200, tags=["运动", "健康"]),
    Product(product_id="P014", name="大疆Mini 4 Pro", category="无人机", price=4788, brand="大疆", seller_id="S11", stock=100, tags=["航拍", "便携"]),
    Product(product_id="P015", name="Switch 2", category="游戏机", price=2499, brand="Nintendo", seller_id="S12", stock=50, tags=["新品", "游戏"]),
]

# Agent-local semantic candidates: deliberately excluded from MOCK_PRODUCTS so
# database initialization and persistent product data remain unchanged.
SEMANTIC_CANDIDATES = [
    Product(product_id="P016", name="小米15影像版", category="手机", price=4499, brand="小米", seller_id="S04", stock=450, tags=["拍照", "影像", "徕卡", "旗舰"]),
    Product(product_id="P017", name="vivo X200", category="手机", price=4299, brand="vivo", seller_id="S13", stock=380, tags=["拍照", "影像", "人像", "长焦"]),
    Product(product_id="P018", name="OPPO Find X8", category="手机", price=4199, brand="OPPO", seller_id="S14", stock=420, tags=["拍照", "影像", "人像", "旗舰"]),
]

CATEGORY_ALIASES = {
    "手机": ("手机", "智能手机"),
    "耳机": ("耳机",),
    "平板": ("平板",),
    "笔记本": ("笔记本", "电脑"),
    "显示器": ("显示器",),
    "存储": ("存储", "SSD", "固态硬盘", "移动硬盘", "硬盘"),
    "配件": ("配件", "充电器"),
    "穿戴": ("手表", "穿戴"),
    "无人机": ("无人机",),
    "游戏机": ("游戏机",),
}

FEATURE_ALIASES = {
    "拍照": ("拍照", "摄影", "影像", "相机", "人像", "长焦", "航拍"),
}

KNOWN_BRANDS = tuple(sorted(
    {product.brand for product in [*MOCK_PRODUCTS, *SEMANTIC_CANDIDATES] if product.brand},
    key=len,
    reverse=True,
))


class ProductRecAgent(BaseAgent):
    def __init__(self):
        settings = get_settings()
        super().__init__(
            name="product_rec",
            timeout=settings.agent_timeout_product_rec,
            max_retries=1,
            enforce_timeout=True,
        )
        self.llm = ChatOpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            model=settings.llm_model,
            temperature=0.3,
            max_tokens=512,
            max_retries=0,
        )
        self.vector_store: Any = None  # injected in Phase 2
        self.product_repository = ProductRepository(#返回查询到的全部商品,优先返回datatbse原有的数据，若没有则输入MOCK_PRODUCTS
            database_service=DatabaseService(),#初始化数据库服务函数，链接本地db文件地址
            fallback_products=MOCK_PRODUCTS,
        )
        self.product_query_service = ProductQueryService(#利用类型查询数据（关键词等），优先mcp，其次本地数据库
            product_repository=self.product_repository,
            mcp_client=get_shared_mcp_client(),
            mcp_enabled=settings.mcp_enabled,
        )

    async def _execute(self, **kwargs: Any) -> ProductRecResult:
        user_profile: UserProfile | None = kwargs.get("user_profile")
        num_items: int = kwargs.get("num_items", 10)
        query = str(kwargs.get("query") or kwargs.get("user_query") or "").strip()
        intent = self._build_search_intent(query, user_profile)#将query提取硬阈值特征，并且与用户画像进行匹配（软偏好排序）
        intent["query"] = query

        if "candidates" in kwargs:
            # Rerank MUST consume the exact inventory-checked snapshot, without recall.
            candidates = [copy_candidate(p) for p in kwargs["candidates"]]
            if any(isinstance(p, HybridProduct) for p in candidates):
                intent["semantic_retrieved"] = True
            candidates = self._filter_and_score(candidates, intent)
        else:
            candidates = await self._recall(user_profile, num_items * 3, intent)#根据用户爱好与库存推荐（就是用RAG）
        candidates = list({p.product_id: p for p in candidates}.values())
        strategy = kwargs.get("strategy")
        if strategy is not None:
            if strategy not in {"relevance", "value"}:
                raise ValueError("unsupported recommendation strategy")
            # Both arms operate AFTER the existing hard-constraint filter and on
            # the same inventory snapshot. Neither adds an LLM generation.
            ordered = sorted(candidates, key=(lambda p: (-p.score, p.price, p.product_id))
                             if strategy == "relevance" else (lambda p: (p.price, -p.score, p.product_id)))
            ranked_ids = [p.product_id for p in ordered[:num_items]]
        else:
            ranked_ids = await self._rerank(user_profile, candidates, num_items, intent)
        generation = intent.get("generation")

        # 构建字典：product_id → 商品对象，方便快速查找
        id_to_product = {p.product_id: p for p in candidates}
        final_products = []
        # 按LLM输出的顺序，把真实商品对象拿出来
        for pid in ranked_ids:
            if pid in id_to_product:
                final_products.append(id_to_product[pid])
        if len(final_products) < num_items:
            for p in candidates:
                if p.product_id not in ranked_ids:
                    final_products.append(p)
                    if len(final_products) >= num_items:
                        break

        return ProductRecResult(
            success=not (generation and generation.degraded),
            products=final_products[:num_items],
            recall_strategy="collaborative_filter+vector+hot",
            data={
                "candidate_count": len(candidates),
                "executed_strategy": strategy,
                "rag_used": bool(intent.get("semantic_retrieved")),
                "reranked": len(ranked_ids),
                "no_matching_products": bool(intent["has_hard_constraints"] and not candidates),
                "hard_constraints": {
                    "category": intent["category"],
                    "min_price": intent["min_price"],
                    "max_price": intent["max_price"],
                    "brand": intent["brand"],
                },
                "semantic_preferences": sorted(intent["features"]),
                "generation_attempts": generation.attempts if generation else 0,
            },
            confidence=0.0 if generation and generation.degraded else 0.8,
            degraded=bool(generation and generation.degraded),
            error_code=generation.error_code if generation else None,
            error=generation.error if generation else None,
        )

    async def _recall(
        self,
        profile: UserProfile | None,#用户爱好
        limit: int,#召回数量
        intent: dict[str, Any] | None = None,#从query提取出来的关键词
    ) -> list[Product]:
        """Multi-strategy recall: collaborative filtering + vector search + popularity."""
        if self.vector_store:
            pass  # Phase 2: real vector search

        self.product_query_service.product_repository = self.product_repository#到基础候选商品（一般是数据库查询、基础规则召回，比如热门商品）
        candidates = await self.product_query_service.search_products()#把已召回商品 id 放进集合，用来去重
        candidate_ids = {product.product_id for product in candidates}
        candidates.extend(
            product.model_copy(deep=True)
            for product in [*MOCK_PRODUCTS, *SEMANTIC_CANDIDATES]
            if product.product_id not in candidate_ids
        )

        intent = intent or self._build_search_intent("", profile)
        # Resolve vector IDs against current structured products, never against
        # stale vector metadata. Existing rule filtering still runs first.语义向量检索（向量打分，融合多路召回）
        semantic_search = getattr(self.product_query_service, "semantic_search_products", None)#语义向量检索
        semantic_scores = {}
        if semantic_search is not None and intent.get("query"):
            response = await semantic_search(intent["query"], min(100, max(limit, len(candidates))))
            for hit in response.get("hits", []):
                try:
                    value = float(hit["similarity"])
                    if -1 <= value <= 1 and hit["product_id"] in {p.product_id for p in candidates}:
                        semantic_scores[hit["product_id"]] = value
                except (KeyError, TypeError, ValueError):
                    continue
        if semantic_scores:
            from services.hybrid_retrieval import blend_candidates
            #用 intent 里面的硬约束过滤商品 + 规则打分（就是上一节的硬约束：品类、价格、品牌过滤）
            candidates = self._filter_and_score(candidates, intent)
            #**混合多路分数**，把规则打分 和 向量相似度分数加权融合；权重来自配置`rag_semantic_weight`
            candidates = blend_candidates(candidates, semantic_scores, get_settings().rag_semantic_weight)
            intent["semantic_retrieved"] = True
            return candidates[:limit]
        if intent["has_constraints"] or intent["has_soft_preferences"]:
            candidates = self._filter_and_score(candidates, intent)
            return candidates[:limit]

        if profile and profile.preferred_categories:#用户画像存在，并且用户设置了偏好分类，才执行排序逻辑。无搜索意图，纯个性化推荐分支（首页推荐场景）
            preferred = set(profile.preferred_categories)
            candidates.sort(
                key=lambda p: (p.category in preferred, p.stock > 0, random.random()),#p.stock > 0：有库存的商品优先，库存 > 0 排前面
                reverse=True,
            )

        return candidates[:limit]

    async def _rerank(
        self,
        profile: UserProfile | None,
        candidates: list[Product],
        num_items: int,
        intent: dict[str, Any] | None = None,
    ) -> list[str]:
        if intent and (intent.get("semantic_retrieved") or intent["has_constraints"] or intent["has_soft_preferences"]):
            return [product.product_id for product in candidates[:num_items]]
        if not profile:
            return [p.product_id for p in candidates[:num_items]]

        profile_summary = {
            "segments": [s.value for s in profile.segments],
            "preferred_categories": profile.preferred_categories,
            "price_range": list(profile.price_range),
        }
        candidate_summary = [
            {"id": p.product_id, "name": p.name, "category": p.category, "price": p.price, "tags": p.tags}
            for p in candidates
        ]
        prompt = RERANK_PROMPT.format(
            num_items=num_items,
            user_profile=json.dumps(profile_summary, ensure_ascii=False),
            candidates=json.dumps(candidate_summary, ensure_ascii=False),
        )
        messages = [
            SystemMessage(content="你是电商推荐排序专家。"),
            HumanMessage(content=prompt),
        ]
        generation = await generate_validated(
            self, messages,
            lambda raw: self._parse_ranked_ids(raw, {p.product_id for p in candidates}),
            [p.product_id for p in candidates[:num_items]],
        )
        if intent is not None:
            intent["generation"] = generation
        return generation.value

    @staticmethod
    def _parse_ranked_ids(raw, candidate_ids):
        ids = TypeAdapter(list[StrictStr]).validate_python(parse_json(raw))
        if not set(ids) <= candidate_ids:
            raise OutputError("LLM_BUSINESS_ERROR", "IDs must belong to the provided candidates")
        return list(dict.fromkeys(ids))

    def _fallback(self, latency_ms, exc):
        return ProductRecResult(**super()._fallback(latency_ms, exc).model_dump(), products=[])

    @staticmethod
    def _build_search_intent(#
        query: str,
        profile: UserProfile | None,#用户历史偏好
    ) -> dict[str, Any]:
        """Extract deterministic category, budget and feature constraints."""
        # Current query defines hard constraints. Profile-derived values are
        # deliberately kept separate and may only influence ranking.
        query_text = query.lower()#统一小写

        category = next(#硬阈值匹配
            (
                category_name
                for category_name, aliases in CATEGORY_ALIASES.items()
                if any(alias.lower() in query_text for alias in aliases)
            ),
            None,
        )

        max_price: float | None = None
        price_patterns = (
            r"(?:预算|价格)?\s*(\d+(?:\.\d+)?)\s*(?:元)?\s*(?:以内|以下|之内|不超过)",
            r"预算\s*(?:是|为|约)?\s*(\d+(?:\.\d+)?)",
        )
        for pattern in price_patterns:
            match = re.search(pattern, query_text)#抓到数字 → 转为浮点数作为价格上限。匹配成功就跳出循环。
            if match:
                max_price = float(match.group(1))
                break

        min_price: float | None = None
        min_price_patterns = (
            r"(?:预算|价格)?\s*(\d+(?:\.\d+)?)\s*(?:元)?\s*(?:以上|起|起步|不低于)",
            r"(?:最低|min)\s*(?:是|为)?\s*(\d+(?:\.\d+)?)",
        )
        for pattern in min_price_patterns:
            match = re.search(pattern, query_text)
            if match:
                min_price = float(match.group(1))
                break

        brand = next(#提取品牌 brand（硬约束）
            (known_brand for known_brand in KNOWN_BRANDS if known_brand.lower() in query_text),
            None,
        )

        features = {#提取商品特征 features（软约束）
            feature
            for feature, aliases in FEATURE_ALIASES.items()
            if any(alias.lower() in query_text for alias in aliases)
        }

        #解析用户画像 profile 的偏好
        profile_text = ""
        profile_categories: set[str] = set()
        profile_features: set[str] = set()
        profile_price_range: tuple[float, float] | None = None
        if profile:
            profile_text = " ".join([
                *profile.preferred_categories,
                *(str(value) for value in profile.real_time_tags.values()),
            ]).lower()
            # 从画像文本提取偏好品类
            profile_categories = {
                category_name
                for category_name, aliases in CATEGORY_ALIASES.items()
                if any(alias.lower() in profile_text for alias in aliases)
            }
            # 从画像提取偏好特征
            profile_features = {
                feature
                for feature, aliases in FEATURE_ALIASES.items()
                if any(alias.lower() in profile_text for alias in aliases)
            }
            if profile.price_range != (0.0, 10000.0):
                profile_price_range = tuple(map(float, profile.price_range))

        has_hard_constraints = bool(
            category or min_price is not None or max_price is not None or brand
        )
        has_soft_preferences = bool(
            features or profile_categories or profile_features or profile_price_range
        )
        return {
            "category": category,
            "min_price": min_price,
            "max_price": max_price,
            "brand": brand,
            "features": features,
            "profile_categories": profile_categories,
            "profile_features": profile_features,
            "profile_price_range": profile_price_range,
            "has_hard_constraints": has_hard_constraints,
            "has_soft_preferences": has_soft_preferences,
            "has_constraints": has_hard_constraints or bool(features),
        }

    @staticmethod
    def _filter_and_score(#
        products: list[Product],
        intent: dict[str, Any],
    ) -> list[Product]:
        """Apply hard constraints, then assign a stable, explainable score."""
        category = intent["category"]
        min_price = intent.get("min_price")
        max_price = intent["max_price"]
        brand = intent.get("brand")
        features: set[str] = intent["features"]
        profile_categories: set[str] = intent.get("profile_categories", set())
        profile_features: set[str] = intent.get("profile_features", set())
        profile_price_range = intent.get("profile_price_range")
        ranked: list[Product] = []

        for product in products:
            if category and product.category != category:
                continue
            if min_price is not None and product.price < min_price:
                continue
            if max_price is not None and product.price > max_price:
                continue
            if brand and product.brand.lower() != brand.lower():
                continue


                """1. 如果用户指定品类 → 商品品类必须完全一致，否则丢弃
2. 如果用户指定最低价格 → 商品价格不能低于下限，否则丢弃
3. 如果用户指定最高价格 → 商品价格不能高于上限，否则丢弃
4. 如果用户指定品牌 → 商品品牌忽略大小写完全匹配，否则丢弃"""

            searchable = " ".join(
                [product.name, product.category, product.brand, *product.tags]
            ).lower()
            matched_features = sum(
                1
                for feature in features
                if any(
                    alias.lower() in searchable
                    for alias in FEATURE_ALIASES[feature]
                )
            )
            score = 1.0
            if category:
                score += 40.0
            if min_price is not None:
                score += 20.0
            if max_price is not None and max_price > 0:
                score += 20.0 + max(0.0, 10.0 * (1.0 - product.price / max_price))
            if brand:
                score += 40.0
            score += matched_features * 30.0
            if product.category in profile_categories:
                score += 8.0
            if profile_price_range and profile_price_range[0] <= product.price <= profile_price_range[1]:
                score += 5.0
            matched_profile_features = sum(
                1
                for feature in profile_features
                if any(
                    alias.lower() in searchable
                    for alias in FEATURE_ALIASES[feature]
                )
            )
            score += matched_profile_features * 5.0
            score += min(10.0, sum(tag.lower() in searchable for tag in product.tags))
            if product.stock > 0:
                score += 5.0

            ranked.append(product.model_copy(update={"score": score_with_semantics(product, score)}))

        ranked.sort(key=lambda product: (-product.score, product.price, product.product_id))
        return ranked
