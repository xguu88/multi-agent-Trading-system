"""Persistent stdio MCP client shared by Agent-facing query services."""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anyio
import structlog
from pydantic import ValidationError
from models.tool_schemas import INPUT_MODELS, validate_tool_output
from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client

from config import get_settings

logger = structlog.get_logger()

STOPPED = "STOPPED"
STARTING = "STARTING"
READY = "READY"
FAILED = "FAILED"
CLOSING = "CLOSING"
_STOP = object()


@dataclass
class _ToolRequest:
    tool_name: str
    arguments: dict[str, Any]
    future: asyncio.Future[Any]
    reconnect_attempts: int = 0
    deadline: float = float("inf")
    state: str = "QUEUED"


class MCPClient:
    """Own one long-lived MCP subprocess/session and serialize tool calls."""

    def __init__(
        self,
        enabled: bool | None = None,
        server_path: str | None = None,
        timeout: float | None = None,
        server: Any | None = None,
    ) -> None:
        settings = get_settings()
        self.enabled = settings.mcp_enabled if enabled is None else enabled
        configured_path = server_path or settings.mcp_server_path
        self.timeout = settings.mcp_timeout if timeout is None else timeout
        self.server = server

        project_root = Path(__file__).resolve().parent.parent
        path = Path(configured_path)
        self.server_path = path if path.is_absolute() else project_root / path
        self.project_root = project_root

        self.state = STOPPED
        self.start_count = 0
        self._loop: asyncio.AbstractEventLoop | None = None
        self._start_lock: asyncio.Lock | None = None
        self._queue: asyncio.Queue[_ToolRequest | object] | None = None
        self._worker_task: asyncio.Task[None] | None = None
        self._ready_future: asyncio.Future[bool] | None = None

    def _bind_loop(self) -> asyncio.AbstractEventLoop:
        loop = asyncio.get_running_loop()
        if self._loop is not None and self._loop is not loop:
            if self._worker_task is not None and not self._worker_task.done():
                raise RuntimeError("MCPClient cannot be shared across active event loops")
            self._reset_runtime()
        if self._loop is None:
            self._loop = loop
            self._start_lock = asyncio.Lock()
        return loop

    def _reset_runtime(self) -> None:
        self.state = STOPPED
        self._loop = None
        self._start_lock = None
        self._queue = None
        self._worker_task = None
        self._ready_future = None

    def _client_target(self) -> Any:
        if self.server is not None:
            return self.server
        parameters = StdioServerParameters(
            command=sys.executable,
            args=[str(self.server_path)],
            cwd=self.project_root,
        )
        return stdio_client(parameters)

    async def start(self) -> bool:
        """Start the worker/session once; safe to call repeatedly."""
        if not self.enabled:
            return False
        if self.server is None and not self.server_path.is_file():
            logger.warning(
                "mcp_client.server_missing",
                server_path=str(self.server_path),
            )
            return False

        loop = self._bind_loop()
        assert self._start_lock is not None
        async with self._start_lock:
            if (
                self.state == READY
                and self._worker_task is not None
                and not self._worker_task.done()
            ):
                return True
            if self._worker_task is None or self._worker_task.done():
                self.state = STARTING
                self._queue = asyncio.Queue(maxsize=256)
                self._ready_future = loop.create_future()
                self._worker_task = loop.create_task(
                    self._run_worker(), name="persistent-mcp-client"
                )
            ready_future = self._ready_future

        assert ready_future is not None
        try:
            return await asyncio.wait_for(
                asyncio.shield(ready_future), timeout=self.timeout
            )
        except Exception as exc:
            logger.warning("mcp_client.start_failed", error_type=type(exc).__name__)
            return False

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> Any | None:
        if tool_name in INPUT_MODELS:
            try:
                arguments = INPUT_MODELS[tool_name].model_validate(arguments).model_dump()
            except ValidationError as exc:
                logger.warning("mcp_client.invalid_arguments", tool_name=tool_name,
                               error_code="MCP_SCHEMA_ERROR",
                               fields=[str(e["loc"]) for e in exc.errors(include_input=False)])
                return None
        if not await self.start():
            return self._order_outcome(arguments, "NOT_EXECUTED") if tool_name == "place_order" else None

        loop = self._bind_loop()
        assert self._queue is not None
        future: asyncio.Future[Any] = loop.create_future()
        request = _ToolRequest(tool_name, arguments, future, deadline=loop.time() + self.timeout)
        future.add_done_callback(lambda f: None if f.cancelled() else f.exception())
        try:
            self._queue.put_nowait(request)
        except asyncio.QueueFull:
            future.cancel()
            return self._order_outcome(arguments, "NOT_EXECUTED") if tool_name == "place_order" else None
        try:
            result = await asyncio.wait_for(
                asyncio.shield(future), timeout=self.timeout
            )
            if result is None and request.state == "EXPIRED":
                return self._order_outcome(arguments, "NOT_EXECUTED") if tool_name == "place_order" else None
            decoded = self._decode_result(tool_name, result)
            if tool_name == "place_order" and decoded is None:
                return self._order_outcome(arguments, "UNKNOWN")
            return decoded
        except asyncio.CancelledError:
            if request.state == "QUEUED":
                request.state = "ABANDONED"
            future.cancel()
            raise
        except ValidationError as exc:
            logger.warning("mcp_client.invalid_result", tool_name=tool_name,
                           error_code="MCP_SCHEMA_ERROR",
                           fields=[str(e["loc"]) for e in exc.errors(include_input=False)])
            return self._order_outcome(arguments, "UNKNOWN") if tool_name == "place_order" else None
        except Exception as exc:
            logger.warning(
                "mcp_client.call_failed",
                tool_name=tool_name,
                error_type=type(exc).__name__,
            )
            status = "UNKNOWN" if request.state in {"STARTED", "COMPLETED"} else "NOT_EXECUTED"
            if request.state == "QUEUED":
                request.state = "EXPIRED"
            future.cancel()
            return self._order_outcome(arguments, status) if tool_name == "place_order" else None

    @staticmethod
    def _order_outcome(arguments, state):
        return {"status": state, "product_id": arguments["product_id"],
                "quantity": arguments["quantity"],
                "error_code": "ORDER_OUTCOME_UNKNOWN" if state == "UNKNOWN" else "ORDER_NOT_EXECUTED"}

    async def close(self) -> None:
        """Stop the owned session/process; repeated calls are harmless."""
        if self._worker_task is None or self._worker_task.done():
            self._reset_runtime()
            return
        self._bind_loop()
        self.state = CLOSING
        assert self._queue is not None
        self._fail_queued_requests(ConnectionError("MCP client closing"))
        self._queue.put_nowait(_STOP)
        worker = self._worker_task
        try:
            await asyncio.wait_for(
                asyncio.shield(worker), timeout=max(self.timeout, 1.0)
            )
        except asyncio.TimeoutError:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
        finally:
            self._reset_runtime()

    async def _run_worker(self) -> None:
        pending: _ToolRequest | None = None
        try:
            while True:
                target = self._client_target()
                try:
                    async with Client(
                        target,
                        read_timeout_seconds=self.timeout,
                    ) as client:
                        self.start_count += 1
                        self.state = READY
                        if self._ready_future is not None and not self._ready_future.done():
                            self._ready_future.set_result(True)

                        while True:
                            request_or_stop = pending
                            pending = None
                            if request_or_stop is None:
                                assert self._queue is not None
                                request_or_stop = await self._queue.get()
                            if request_or_stop is _STOP:
                                return
                            assert isinstance(request_or_stop, _ToolRequest)
                            request = request_or_stop
                            # No await between checking validity and marking STARTED.
                            if request.state in {"EXPIRED", "ABANDONED"} or request.future.cancelled() or asyncio.get_running_loop().time() >= request.deadline:
                                request.state = "EXPIRED"
                                self._finish_request(request, result=None)
                                continue
                            request.state = "STARTED"
                            try:
                                result = await client.call_tool(
                                    request.tool_name,
                                    request.arguments,
                                    read_timeout_seconds=self.timeout,
                                )
                            except asyncio.CancelledError:
                                self._finish_request(request, exception=ConnectionError("MCP worker closed"))
                                raise
                            except Exception as exc:
                                if (
                                    self._is_transport_failure(exc)
                                    and request.tool_name != "place_order"
                                    and request.reconnect_attempts < 1
                                ):
                                    request.reconnect_attempts += 1
                                    request.state = "QUEUED"
                                    pending = request
                                    self.state = STARTING
                                    logger.warning(
                                        "mcp_client.transport_reconnect",
                                        tool_name=request.tool_name,
                                        error_type=type(exc).__name__,
                                    )
                                    break
                                self._finish_request(request, exception=exc)
                            else:
                                self._finish_request(request, result=result)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self.state = FAILED
                    if self._ready_future is not None and not self._ready_future.done():
                        self._ready_future.set_result(False)
                    if pending is not None:
                        self._finish_request(pending, exception=exc)
                        pending = None
                    self._fail_queued_requests(exc)
                    logger.warning("mcp_client.session_failed", error_type=type(exc).__name__)
                    return
        finally:
            self._fail_queued_requests(ConnectionError("MCP worker stopped"))
            if self.state != FAILED:
                self.state = STOPPED

    @staticmethod
    def _finish_request(
        request: _ToolRequest,
        *,
        result: Any | None = None,
        exception: Exception | None = None,
    ) -> None:
        if request.state == "STARTED" and exception is None:
            request.state = "COMPLETED"
        if request.future.done():
            return
        if exception is not None:
            request.future.set_exception(exception)
        else:
            request.future.set_result(result)

    def _fail_queued_requests(self, exc: Exception) -> None:
        if self._queue is None:
            return
        while True:
            try:
                item = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            if isinstance(item, _ToolRequest):
                item.state = "EXPIRED"
                self._finish_request(item, exception=exc)

    @classmethod
    def _is_transport_failure(cls, exc: BaseException) -> bool:
        if isinstance(exc, BaseExceptionGroup):
            return any(cls._is_transport_failure(item) for item in exc.exceptions)
        if isinstance(
            exc,
            (
                BrokenPipeError,
                ConnectionError,
                EOFError,
                anyio.BrokenResourceError,
                anyio.ClosedResourceError,
                anyio.EndOfStream,
            ),
        ):
            return True
        message = str(exc).lower()
        return any(
            marker in message
            for marker in ("broken pipe", "end of stream", "session closed", "process exited")
        )

    @staticmethod
    def _decode_result(tool_name: str, result: Any) -> Any | None:
        if result.is_error:
            logger.warning("mcp_client.tool_error", tool_name=tool_name, error_code="MCP_TOOL_ERROR")
            return None
        if result.structured_content is not None:
            return validate_tool_output(tool_name, result.structured_content)
        for content in result.content:
            text = getattr(content, "text", None)
            if text:
                try:
                    return validate_tool_output(tool_name, json.loads(text))
                except json.JSONDecodeError:
                    continue
        return None


_shared_mcp_client: MCPClient | None = None


def get_shared_mcp_client() -> MCPClient:
    """Return the single MCP lifecycle manager for this Python process."""
    global _shared_mcp_client
    if _shared_mcp_client is None:
        _shared_mcp_client = MCPClient()
    return _shared_mcp_client


async def close_shared_mcp_client() -> None:
    if _shared_mcp_client is not None:
        await _shared_mcp_client.close()
