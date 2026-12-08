from __future__ import annotations

import asyncio
import time
from contextvars import ContextVar
from abc import ABC, abstractmethod
from typing import Any

import structlog
from tenacity import retry, stop_after_attempt, wait_exponential

from models.schemas import AgentResult

logger = structlog.get_logger()


class BaseAgent(ABC):
    """All agents inherit from this base class with retry, timeout, and fallback."""

    def __init__(
        self,
        name: str,
        timeout: float = 10.0,
        max_retries: int = 2,
        enforce_timeout: bool = False,
    ):
        self.name = name
        self.timeout = timeout
        self.max_retries = max_retries
        self.enforce_timeout = enforce_timeout
        self._call_count = 0
        self._error_count = 0
        self._deadline = ContextVar(f"{name}_deadline", default=None)

    @property
    def remaining_budget(self) -> float:
        deadline = self._deadline.get()
        return max(0.0, deadline - time.perf_counter()) if deadline is not None else self.timeout

    @abstractmethod
    async def _execute(self, **kwargs: Any) -> AgentResult:
        """Core logic implemented by each concrete agent."""

    async def run(self, **kwargs: Any) -> AgentResult:
        """Public entry: wraps _execute with timing, retries, and fallback."""
        start = time.perf_counter()
        self._call_count += 1
        token = self._deadline.set(start + self.timeout if self.enforce_timeout else None)

        try:
            if self.enforce_timeout:
                async with asyncio.timeout(self.timeout):#上下文管理器，整个块所有await不能超过self.timeout
                    result = await self._retry_execute(**kwargs) #给异步任务设置超时时间 self.timeout，超时会抛出TimeoutError。
            else:
                result = await self._retry_execute(**kwargs)
            if not isinstance(result, AgentResult):
                raise TypeError("Agent execution must return an AgentResult model")
            result.latency_ms = (time.perf_counter() - start) * 1000
            if not result.success:
                self._error_count += 1
            log = logger.warning if result.degraded or not result.success else logger.info
            log(
                "agent.degraded" if result.degraded else "agent.success" if result.success else "agent.failed",
                agent=self.name,
                latency_ms=round(result.latency_ms, 1),
                success=result.success,
                error_code=result.error_code,
            )
            return result
        except Exception as exc:
            self._error_count += 1
            latency_ms = (time.perf_counter() - start) * 1000
            logger.error(
                "agent.failed",
                agent=self.name,
                error_type=type(exc).__name__,
            )
            return self._fallback(latency_ms, exc)
        finally:
            self._deadline.reset(token)

    async def _retry_execute(self, **kwargs: Any) -> AgentResult:#调用_retry_execute做带重试的执行
        @retry( #给底层的`_execute`方法增加**异步自动重试能力**，失败时自动重试，达到上限后抛出异常。
            stop=stop_after_attempt(self.max_retries),
            wait=wait_exponential(multiplier=0.5, min=0.5, max=4),#**指数退避等待策略**（AI Agent、API 调用最常用，防止短时间疯狂请求打爆服务）
            reraise=True,
        )
        async def _inner():
            return await self._execute(**kwargs)

        return await _inner()

    def _fallback(self, latency_ms: float, exc: Exception) -> AgentResult:
        """Return a degraded but valid result when the agent fails."""
        return AgentResult(
            agent_name=self.name,
            success=False,
            latency_ms=latency_ms,
            error=str(exc) or type(exc).__name__,
            confidence=0.0,
            degraded=True,
            error_code=self._error_code(exc),
        )

    @staticmethod
    def _error_code(exc):
        from pydantic import ValidationError
        from openai import OpenAIError
        import httpx
        from services.llm_validation import OutputError
        if isinstance(exc, OutputError):
            return exc.code
        if isinstance(exc, ValidationError):
            return "SCHEMA_ERROR"
        if isinstance(exc, (OpenAIError, httpx.HTTPError, TimeoutError, ConnectionError)):
            return "EXTERNAL_SERVICE_ERROR"
        return "INTERNAL_ERROR"

    @property
    def error_rate(self) -> float:
        if self._call_count == 0:
            return 0.0
        return self._error_count / self._call_count
