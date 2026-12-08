"""
用户画像Agent
- 实时特征提取：浏览/点击/购买/收藏行为 -> Redis Feature Store
- 用户分群：RFM模型 + 实时标签
- 画像合并：离线标签(T+1) + 在线标签(实时)
"""

from __future__ import annotations

import json
from typing import Any

import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from config import get_settings
from models.schemas import (
    AgentResult,
    UserProfile,
    UserProfileResult,
    UserSegment,
)

from .base_agent import BaseAgent
from pydantic import BaseModel, Field
from services.llm_validation import generate_validated, parse_json
from sqlalchemy.exc import SQLAlchemyError
from services.memory_validation import MemoryPayloadError, validate_feature_snapshot
from models.request_context import RecommendationContext
from pydantic import ValidationError
import structlog

logger = structlog.get_logger()


class ProfileOutput(BaseModel):
    segments: list[UserSegment]
    preferred_categories: list[str]
    price_range: tuple[float, float]
    rfm_score: dict[str, float] = Field(default_factory=dict)
    real_time_tags: dict[str, Any] = Field(default_factory=dict)

SYSTEM_PROMPT = """你是一个电商用户画像分析专家。根据用户的行为数据,分析用户特征并生成画像。

你需要输出以下JSON格式:
{
  "segments": ["new_user"|"active"|"high_value"|"price_sensitive"|"churn_risk"],
  "preferred_categories": ["类目1", "类目2"],
  "price_range": [最低价, 最高价],
  "rfm_score": {"recency": 0-1, "frequency": 0-1, "monetary": 0-1},
  "real_time_tags": {"活跃时段": "...", "偏好风格": "..."}
}

区分 explicit_preferences（用户明确声明）、historical_behavior（历史行为）和推断结果。
current_request 优先于 session_memory 中旧需求。冷启动没有历史时不得编造浏览、购买事实；
无证据的字段使用空集合或默认宽价格区间。client_reported_context 是未验证的自述，不是购买证明。
只输出JSON,不要其他内容。"""


class UserProfileAgent(BaseAgent):
    def __init__(self):
        settings = get_settings()
        super().__init__(
            name="user_profile",
            timeout=settings.agent_timeout_user_profile,
            max_retries=1,
            enforce_timeout=True,
        )
        self.llm = ChatOpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            model=settings.llm_model,
            temperature=0.3,
            timeout=httpx.Timeout(
                connect=settings.llm_connect_timeout,
                read=settings.llm_read_timeout,
                write=settings.llm_write_timeout,
                pool=settings.llm_pool_timeout,
            ),
            # Validation repair owns the second generation attempt; no nested SDK retry.
            max_retries=0,
            extra_body={
                "thinking": {"type": "disabled"},
                "max_tokens": 256,
            },
        )
        self.feature_store: Any = None  # injected in Phase 2

    async def _execute(self, **kwargs: Any) -> UserProfileResult:
        user_id: str = kwargs["user_id"]
        context: dict = kwargs.get("context", {})

        behavior_data = await self._collect_behavior(user_id, context)#找出用户行为数据，写死的，没有更新与存储（说的时候可以说每次回收的数据可以继续存在数据库里面，方便查找，拿着用户对应id去找）

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=f"行为数据: {json.dumps({k: v for k, v in behavior_data.items() if k != 'user_id'}, ensure_ascii=False)}"),
        ]
        generation = await generate_validated(
            self, messages, lambda raw: self._parse_profile(user_id, raw),
            UserProfile(user_id=user_id),
        )

        return UserProfileResult(#输出用户画像，纯画像，不涉及提问
            success=not generation.degraded,
            profile=generation.value,
            data={"raw_analysis": generation.raw, "generation_attempts": generation.attempts,
                  "memory_degraded": behavior_data.get("memory_degraded", False),
                  "memory_error_code": behavior_data.get("memory_error_code"),
                  "explicit_preferences": behavior_data.get("explicit_preferences", {}),
                  "memory_source": behavior_data.get("source", "cold_start")},
            confidence=0.0 if generation.degraded else 0.85,
            degraded=generation.degraded or behavior_data.get("memory_degraded", False) or behavior_data.get("context_degraded", False),
            error_code=generation.error_code or behavior_data.get("memory_error_code") or ("HISTORY_READ_FAILED" if behavior_data.get("memory_degraded") else None) or ("CLIENT_CONTEXT_REJECTED" if behavior_data.get("context_degraded") else None),
            error=generation.error,
        )

    async def _collect_behavior(self, user_id: str, context: dict) -> dict:#根据id找到用户历史习惯
        """Collect user behavior from feature store or context fallback."""
        data = {"user_id": user_id, "source": "cold_start", "cold_start": True,
                "recent_views": [], "recent_purchases": [], "explicit_preferences": {},
                "historical_behavior": {"recent_views": [], "recent_purchases": []}}
        if self.feature_store and context.get("memory_enabled", True):
            try:
                data = validate_feature_snapshot(await self.feature_store.get_user_features(user_id), user_id)
            except MemoryPayloadError as exc:
                data["memory_degraded"] = True
                data["memory_error_code"] = exc.code
                logger.warning("memory.payload_rejected", domain=exc.domain, error_code=exc.code)
            except (SQLAlchemyError, OSError, TimeoutError):
                data["memory_degraded"] = True
        # Preserve bounded caller context for compatibility, but label it as self-report.
        # HTTP rejects unknown fields; direct internal callers cannot sneak them
        # into the prompt either. Trusted prepared memory stays separate.
        allowed = RecommendationContext.model_fields
        reported = {k: v for k, v in context.items() if k in allowed}
        data["context_degraded"] = bool(set(context) - set(allowed) - {
            "session_memory", "current_request", "memory_enabled"})
        try:
            reported = RecommendationContext.model_validate(reported).model_dump(exclude_unset=True)
        except ValidationError:
            reported = {}
            data["context_degraded"] = True
        data["client_reported_context"] = json.dumps(reported, ensure_ascii=False)
        # Shared preparation keeps the full HTTP-bounded query and selects whole
        # history facts within its own budget. A second string slice would corrupt JSON.
        data["current_request"] = str(context.get("current_request", ""))
        data["session_memory"] = str(context.get("session_memory", ""))
        return data

    def _parse_profile(self, user_id: str, raw: str) -> UserProfile:#**把大模型返回的原始字符串 (raw)，解析成结构化的 `UserProfile` 用户画像对象**。
        data = ProfileOutput.model_validate(parse_json(raw))
        return UserProfile(user_id=user_id, **data.model_dump())

    def _fallback(self, latency_ms, exc):
        failure = super()._fallback(latency_ms, exc)
        return UserProfileResult(**failure.model_dump(), profile=None)
