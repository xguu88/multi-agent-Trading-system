"""
库存决策Agent
- 实时库存查询：MCP协议同步WMS
- 库存预警：安全库存阈值 + 补货建议
- 限购策略：基于库存深度 + 促销热度动态调整
"""

from __future__ import annotations

from typing import Any

from models.schemas import InventoryResult, Product, StockState
from services.inventory_query_service import InventoryQueryService, InventoryPolicyQueryService
from models.inventory_batch_read_schemas import BatchInventoryReadResult
from services.mcp_client import get_shared_mcp_client
from services.redis_inventory import RedisInventoryService

from .base_agent import BaseAgent

SAFETY_STOCK_THRESHOLD = 50
LOW_STOCK_THRESHOLD = 100
HOT_ITEM_PURCHASE_LIMIT = 2


class InventoryAgent(BaseAgent):
    def __init__(self, inventory_query_service: InventoryPolicyQueryService | None = None):
        from config import get_settings

        settings = get_settings()
        super().__init__(#调用父类的构造方法，执行父类的初始化逻辑，子类复用父类的初始化能力
            name="inventory",
            timeout=settings.agent_timeout_inventory,#超时设置
        )
        self.db: Any = None  # injected in Phase 2
        if inventory_query_service is not None:
            # Isolated opt-in injection: no v1 client or MCP dependency creation.
            self.redis_service = None
            self.inventory_query_service = inventory_query_service
            return
        self.redis_service = RedisInventoryService(#redis数据库创建
            host=settings.redis_host,
            port=settings.redis_port,
            db=settings.redis_db,
        )
        self.inventory_query_service = InventoryQueryService(#库存查询业务服务，查询redis里面的商品id是否有库存
            mcp_client=get_shared_mcp_client(),
            redis_service=self.redis_service,
            mcp_enabled=settings.mcp_enabled,
        )

    async def _execute(self, **kwargs: Any) -> InventoryResult:
        products: list[Product] = kwargs.get("products", [])

        available = []
        low_stock_alerts = []
        purchase_limits: dict[str, int] = {}

        if self.redis_service is not None:
            self.inventory_query_service.redis_service = self.redis_service
        ids = [product.product_id for product in products]
        details_method = getattr(self.inventory_query_service, "get_batch_stock_details", None)
        if details_method is not None:
            details = await details_method(ids)
            stocks = details.stocks if details is not None else None
            sources = details.sources if details is not None else {}
        else:
            details = None
            stocks = await self.inventory_query_service.get_batch_stock(ids)
            sources = {}
        policy_details = isinstance(details, BatchInventoryReadResult)
        states = {}

        for product in products:
            batch_stock = stocks.get(product.product_id) if stocks is not None else None
            source = sources.get(product.product_id, "mcp_unspecified")
            if batch_stock is None:
                if policy_details:
                    # Authority missing/unknown must not resurrect product.stock.
                    stock = None
                    source = "unknown"
                else:
                    # Existing positive snapshot fallback remains eligible, explicitly degraded.
                    stock = product.stock if product.stock > 0 else None
                    source = "product_stock" if stock is not None else "unknown"
            else:
                stock = batch_stock if source != "unknown" else None
            status = ("unknown" if stock is None else "out_of_stock" if stock <= 0
                      else "confirmed_in_stock" if source == "database" else "degraded_in_stock")
            states[product.product_id] = StockState(stock=stock, status=status, source=source)

            if stock is None or stock <= 0:
                continue

            available.append(product.product_id)

            if stock <= SAFETY_STOCK_THRESHOLD:
                low_stock_alerts.append({
                    "product_id": product.product_id,
                    "name": product.name,
                    "current_stock": stock,
                    "level": "critical",
                    "action": "urgent_restock",
                })
            elif stock <= LOW_STOCK_THRESHOLD:
                low_stock_alerts.append({
                    "product_id": product.product_id,
                    "name": product.name,
                    "current_stock": stock,
                    "level": "warning",
                    "action": "plan_restock",
                })
#判断是否有货

            limit = self._calc_purchase_limit(product, stock)
            if limit is not None:
                purchase_limits[product.product_id] = limit

        degraded = (any(s.status in {"degraded_in_stock", "unknown"} for s in states.values())
                    or (policy_details and details.degraded))
        return InventoryResult(
            success=True,
            available_products=available,
            low_stock_alerts=low_stock_alerts,
            purchase_limits=purchase_limits,
            data={
                "total_checked": len(products),
                "available_count": len(available),
                "alert_count": len(low_stock_alerts),
                "stock_states": {pid: state.model_dump() for pid, state in states.items()},
                **({"inventory_read_details": details.model_dump(mode="json")} if policy_details else {}),
            },
            confidence=0.95,
            stock_states=states,
            degraded=degraded,
            error_code="INVENTORY_DEGRADED" if degraded else None,
        )

    def _fallback(self, latency_ms, exc):
        return InventoryResult(**super()._fallback(latency_ms, exc).model_dump(), available_products=[])

    async def _check_stock(self, product_id: str, fallback_stock: int) -> int | None:
        if self.redis_service is not None:
            self.inventory_query_service.redis_service = self.redis_service
        stock = await self.inventory_query_service.get_stock(product_id)
        if stock is not None:
            return stock
        if isinstance(self.inventory_query_service, InventoryPolicyQueryService):
            return None
        return fallback_stock

    def _calc_purchase_limit(self, product: Product, stock: int) -> int | None:
        """Dynamic purchase limit based on stock depth and product heat."""
        is_hot = "新品" in product.tags or "旗舰" in product.tags
        if stock <= SAFETY_STOCK_THRESHOLD:
            return 1
        if stock <= LOW_STOCK_THRESHOLD and is_hot:
            return HOT_ITEM_PURCHASE_LIMIT
        if is_hot and stock <= 300:
            return 3
        return None
