"""Bounded validation/repair for side-effect-free LLM generation only."""
import json
from dataclasses import dataclass
from typing import Any

import httpx
from openai import OpenAIError
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import ValidationError


class OutputError(ValueError):
    def __init__(self, code, detail):
        self.code, self.detail = code, detail
        super().__init__(detail)


def parse_json(raw):
    if not isinstance(raw, str):
        raise OutputError("LLM_SCHEMA_ERROR", "response must be text")
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0]
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise OutputError("LLM_JSON_ERROR", "invalid JSON") from exc


@dataclass
class Generation:
    value: Any
    raw: str = ""
    attempts: int = 0
    degraded: bool = False
    error_code: str | None = None
    error: str | None = None


async def generate_validated(agent, messages, parser, fallback):
    history = list(messages)
    last_code, detail = None, None
    for attempt in range(2):
        try:
            response = await agent.llm.ainvoke(history)
        except (OpenAIError, httpx.HTTPError, TimeoutError) as exc:
            return Generation(fallback, attempts=attempt + 1, degraded=True,
                              error_code="LLM_EXTERNAL_ERROR", error=type(exc).__name__)
        raw = response.content
        try:
            return Generation(parser(raw), raw=raw, attempts=attempt + 1)
        except ValidationError as exc:
            errors = exc.errors(include_input=False)
            last_code = ("LLM_BUSINESS_ERROR" if all(e["type"] in {
                "value_error", "greater_than", "greater_than_equal", "less_than", "less_than_equal"
            } for e in errors) else "LLM_SCHEMA_ERROR")
            # Do not send rejected values or complete traces back to the provider.
            detail = "; ".join(f"{'.'.join(map(str, e['loc']))}:{e['type']}"
                               for e in errors[:3])
        except OutputError as exc:
            last_code, detail = exc.code, exc.detail
        if attempt == 0 and agent.remaining_budget >= 1.0:
            history.extend([AIMessage(content=raw if isinstance(raw, str) else ""),
                            HumanMessage(content=f"修正上一输出：{detail}。只输出符合要求的JSON。")])
        else:
            break
    return Generation(fallback, attempts=attempt + 1, degraded=True,
                      error_code=last_code, error=detail)
