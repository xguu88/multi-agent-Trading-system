"""
Multi-Agent E-Commerce Recommendation System — FastAPI Entry Point

Endpoints:
  POST /api/v1/recommend          - 获取个性化推荐
  POST /api/v1/recommend/graph    - 通过LangGraph pipeline推荐
  POST /workflow/chat            - 合成数据的隔离Workflow演示，不接管生产推荐
  GET  /api/v1/experiments        - 查看A/B实验状态
  GET  /api/v1/metrics            - 查看系统监控指标
  GET  /health                    - 健康检查
"""

from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from contextlib import asynccontextmanager
from typing import Any

import structlog
import uvicorn
from fastapi import FastAPI, Depends, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from services.security_logging import install_transport_log_boundaries

install_transport_log_boundaries()

from config import get_settings
from models.schemas import RecommendationRequest, RecommendationResponse
from orchestrator.supervisor import SupervisorOrchestrator
from orchestrator.graph import build_recommendation_graph
from routers.orders import router as orders_router
from services.recommendation_memory import get_recommendation_memory, close_recommendation_memory
from routers.memory import router as memory_router
from services.inventory_sync import InventorySyncService
from services.mcp_client import close_shared_mcp_client, get_shared_mcp_client
from services.metrics import MetricsCollector
from services.authentication import Authenticated, require_owner, require_admin
from routers.workflow_chat import router as workflow_chat_router, get_workflow_api_service

#结构化日志库获取日志实例
logger = structlog.get_logger()
#调用配置读取函数，加载项目配置
settings = get_settings()

#指标收集器实例，用于采集业务埋点、统计指标，上报监控数据。
metrics_collector = MetricsCollector()
# 两条推荐路径及反馈入口在请求时共用持久化实验服务。
supervisor = SupervisorOrchestrator()
rec_graph = None


#是 contextlib 的异步上下文管理器装饰器，用来把一个async函数变成异步上下文管理器
@asynccontextmanager
async def lifespan(app: FastAPI):
    global rec_graph#运行在应用启动前：执行 yield 之前的代码
    rec_graph = build_recommendation_graph()#创建langgraph，存入全局变量 rec_graph，让整个 API 都能调用
    inventory_sync = InventorySyncService(#创建后端服务
        host=settings.redis_host,
        port=settings.redis_port,
        db=settings.redis_db,
    )
    try:
        synced_count = await inventory_sync.sync_all_products()
        if synced_count > 0:
            logger.info("inventory_sync.startup_complete", synced_count=synced_count)
        else:
            logger.warning(
                "inventory_sync.startup_degraded",
                synced_count=synced_count,
            )
    except Exception as exc:
        logger.warning("inventory_sync.startup_failed", error_type=type(exc).__name__)
    finally:
        await inventory_sync.close()
    if settings.mcp_enabled:
        mcp_ready = await get_shared_mcp_client().start()
        if mcp_ready:
            logger.info("mcp_client.startup_complete")
        else:
            logger.warning("mcp_client.startup_degraded")
    logger.info("app.startup", model=settings.llm_model)
    try:
        yield#运行在应用关闭时：执行 yield 之后的代码
    finally:
        await close_shared_mcp_client()
        await close_recommendation_memory()
        logger.info("app.shutdown")


app = FastAPI(
    title="Multi-Agent E-Commerce Recommendation System",
    description="用户画像Agent + 商品推荐Agent + 营销文案Agent + 库存决策Agent，并行+聚合模式",
    version="1.0.0",
    lifespan=lifespan,
)#把刚才写的生命周期函数直接绑定给 FastAPI

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_allowed_origins,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Authorization", "Content-Type", "Idempotency-Key"],
)#允许所有域名、所有请求方法、所有请求头访问 API

app.include_router(orders_router)
app.include_router(memory_router)
app.include_router(workflow_chat_router)


def _get_isolated_workflow_api_service():
    """Request-scoped demo composition; no production Agents/clients or writes.

    Fresh Stage 6.1 ports avoid sharing its mutable fixture intent between HTTP
    requests. This deliberately does NOT use supervisor, rec_graph or user memory.
    """
    from scripts.run_workflow_demo import offline_dependencies
    from orchestrator.query_graph_executor import QueryGraphExecutor
    from services.query_workflow_service import QueryWorkflowService
    from services.workflow_api_service import WorkflowAPIService
    dependencies = offline_dependencies(mode='catalog')
    executor = QueryGraphExecutor(mode='business',
        product_agent=dependencies['product_agent'], inventory_agent=dependencies['inventory_agent'],
        marketing_agent=dependencies['marketing_agent'])
    workflow = QueryWorkflowService(query_agent=dependencies['query_agent'],
        planner_agent=dependencies['planner_agent'], graph_executor=executor)
    return WorkflowAPIService(workflow)


# Explicit DI on the existing app: no second FastAPI instance or global Agents.
app.dependency_overrides[get_workflow_api_service] = _get_isolated_workflow_api_service


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError):
    if request.scope.get('path') == '/workflow/chat':
        from models.workflow_api_schema import WorkflowChatResponse
        from models.workflow_trace import WorkflowTrace
        result = WorkflowChatResponse(success=False, status='failure', error_code='QUERY_ERROR',
            trace=WorkflowTrace(status='failure', error_stage='QUERY'))
        return JSONResponse(status_code=422, content=result.model_dump(mode='json'))
    # FastAPI's default errors echo rejected inputs (including credential fields).
    return JSONResponse(status_code=422, content={"detail": [
        {"loc": e["loc"], "type": e["type"], "msg": "Invalid request data"}
        for e in exc.errors()]})


@app.exception_handler(Exception)
async def internal_error(request: Request, exc: Exception):
    import traceback
    # Keep source locations for diagnosis, not locals, request URLs or raw errors.
    frames = [{"file": os.path.basename(f.filename), "function": f.name, "line": f.lineno}
              for f in traceback.extract_tb(exc.__traceback__)[-8:]]
    logger.error("api.internal_error", error_type=type(exc).__name__, frames=frames)
    return JSONResponse(status_code=500, content={"detail": {"error_code": "INTERNAL_ERROR"}})


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.post("/api/v1/recommend", response_model=RecommendationResponse)#指定返回数据模型，FastAPI 自动做输出校验、序列化、生成接口文档。
async def recommend(request: RecommendationRequest, principal: Authenticated):
    """使用Supervisor编排器进行推荐 (生产推荐用法)"""
    require_owner(principal, request.user_id)
    response = await supervisor.recommend(request)
    _collect_metrics(response)
    return response


@app.post("/api/v1/recommend/graph", response_model=RecommendationResponse)
async def recommend_via_graph(request: RecommendationRequest, principal: Authenticated):
    """使用LangGraph状态图进行推荐 (展示LangGraph能力)"""
    require_owner(principal, request.user_id)
    if not rec_graph:
        from fastapi import HTTPException
        raise HTTPException(status_code=503, detail="Graph not initialized")
    state = {
        "user_id": request.user_id,
        "scene": request.scene,
        "num_items": request.num_items,
        "context": request.context,
        "session_id": request.session_id,
    }
    result = await rec_graph.ainvoke(state)
    return result["response"]


@app.get("/api/v1/experiments", dependencies=[Depends(require_admin)])
async def get_experiments():
    """查看所有A/B实验状态"""
    from routers.memory import storage_call
    runtime = get_recommendation_memory()
    rows = await storage_call(runtime.store.stats())
    return {runtime.store.EXPERIMENT: {"mode": settings.experiment_mode,
        "enabled": settings.ab_test_enabled, "groups": rows,
        "strategies": runtime.store.STRATEGIES, "reward": "one verified click/purchase per exposure"}}


@app.get("/api/v1/metrics", dependencies=[Depends(require_admin)])
async def get_metrics():
    """查看系统监控指标"""
    return {
        "agents": metrics_collector.get_agent_stats(),
        "business": metrics_collector.get_business_stats(),
    }


@app.post("/api/v1/experiments/{experiment_id}/outcome", dependencies=[Depends(require_admin)])
async def record_outcome(experiment_id: str, group: str, success: bool):
    """记录A/B测试结果,更新Thompson Sampling"""
    from fastapi import HTTPException
    raise HTTPException(status_code=410, detail={"error_code": "LEGACY_OUTCOME_DISABLED",
        "message": "Use /api/v1/feedback with a recorded exposure_id; client groups are not trusted"})


def _collect_metrics(response: RecommendationResponse):
    for name, result in response.agent_results.items():
        metrics_collector.record_agent_call(
            agent_name=name,
            success=result.success,
            latency_ms=result.latency_ms,
        )


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
