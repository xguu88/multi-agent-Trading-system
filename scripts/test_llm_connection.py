"""Minimal production-equivalent DeepSeek connectivity diagnostic.

This intentionally bypasses FastAPI, LangGraph, and Agents while using the
same Settings and ChatOpenAI-compatible client as the production LLM path.
"""

from __future__ import annotations

import asyncio
import os
import re
import ssl
import time
from datetime import datetime, timezone
from pathlib import Path
import sys

import httpx
import openai
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import get_settings


PROXY_NAMES = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _redact(message: str, api_key: str) -> str:
    safe = message.replace(api_key, "***") if api_key else message
    return re.sub(r"(https?://)[^/@\s]+@", r"\1***@", safe)


def _exception_chain(exc: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        chain.append(current)
        current = current.__cause__ or current.__context__
    return chain


def _category(chain: list[BaseException]) -> str:
    status = next(
        (getattr(item, "status_code", None) for item in chain if getattr(item, "status_code", None)),
        None,
    )
    if status in (401, 403, 429):
        return f"HTTP_{status}"
    if isinstance(status, int) and status >= 500:
        return "HTTP_5XX"
    if any(isinstance(item, (openai.APITimeoutError, httpx.ConnectTimeout)) for item in chain):
        return "CONNECT_TIMEOUT" if any(isinstance(item, httpx.ConnectTimeout) for item in chain) else "TIMEOUT"
    if any(isinstance(item, httpx.ReadTimeout) for item in chain):
        return "READ_TIMEOUT"
    if any(isinstance(item, (httpx.ProxyError,)) for item in chain):
        return "PROXY_ERROR"
    if any(isinstance(item, ssl.SSLError) for item in chain):
        return "SSL_ERROR"
    text = " ".join(str(item).lower() for item in chain)
    if "name or service not known" in text or "getaddrinfo" in text or "dns" in text:
        return "DNS_ERROR"
    if "connection refused" in text or "actively refused" in text:
        return "CONNECTION_REFUSED"
    if any(isinstance(item, (openai.APIConnectionError, httpx.ConnectError)) for item in chain):
        return "CONNECTION_ERROR"
    return "UNKNOWN"


async def main() -> int:
    settings = get_settings()
    api_key = settings.llm_api_key
    print("config_loaded=true")
    print(f"base_url={settings.llm_base_url}")
    print(f"model={settings.llm_model}")
    print(f"key_loaded={str(bool(api_key)).lower()}")
    for name in PROXY_NAMES:
        print(f"{name}={'SET' if os.getenv(name) else 'NOT SET'}")

    client = ChatOpenAI(
        api_key=api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        temperature=0,
        max_tokens=16,
    )
    started = time.perf_counter()
    print(f"request_start={_now()}")
    try:
        response = await client.ainvoke([HumanMessage(content="Reply only with OK")])
        latency_ms = (time.perf_counter() - started) * 1000
        print(f"request_end={_now()}")
        print(f"latency_ms={latency_ms:.2f}")
        print("success=true")
        print(f"response={str(response.content).strip()}")
        return 0
    except Exception as exc:
        latency_ms = (time.perf_counter() - started) * 1000
        chain = _exception_chain(exc)
        root = chain[-1]
        print(f"request_end={_now()}")
        print(f"latency_ms={latency_ms:.2f}")
        print("success=false")
        print(f"error_category={_category(chain)}")
        print(f"error_type={type(exc).__module__}.{type(exc).__name__}")
        print(f"root_error_type={type(root).__module__}.{type(root).__name__}")
        print(f"error_message={_redact(str(exc), api_key)}")
        print(f"root_error_message={_redact(str(root), api_key)}")
        print("exception_chain=" + " -> ".join(type(item).__name__ for item in chain))
        return 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
