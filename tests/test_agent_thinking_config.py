"""Agent-scoped DeepSeek thinking configuration regression tests."""

from __future__ import annotations

import asyncio

from langchain_core.messages import HumanMessage

from agents.marketing_copy_agent import MarketingCopyAgent
from agents.product_rec_agent import ProductRecAgent
from agents.user_profile_agent import UserProfileAgent
from models.schemas import AgentResult


def _request_payload(agent) -> dict:
    return agent.llm._get_request_payload([HumanMessage(content="payload probe")])


def test_user_profile_explicitly_disables_thinking_in_request_payload():
    agent = UserProfileAgent()

    assert agent.llm.extra_body["thinking"] == {"type": "disabled"}
    payload = _request_payload(agent)
    assert payload["extra_body"]["thinking"] == {"type": "disabled"}
    assert payload["model"] == agent.llm.model_name
    assert payload["temperature"] == 0.3
    assert payload["extra_body"]["max_tokens"] == 256
    assert "max_completion_tokens" not in payload


def test_marketing_copy_explicitly_disables_thinking_in_request_payload():
    agent = MarketingCopyAgent()

    assert agent.llm.extra_body["thinking"] == {"type": "disabled"}
    payload = _request_payload(agent)
    assert payload["extra_body"]["thinking"] == {"type": "disabled"}
    assert payload["model"] == agent.llm.model_name
    assert payload["temperature"] == 0.9
    assert payload["extra_body"]["max_tokens"] == 512
    assert "max_completion_tokens" not in payload


def test_thinking_configuration_is_agent_scoped():
    product_agent = ProductRecAgent()

    assert product_agent.llm.extra_body is None
    assert "thinking" not in _request_payload(product_agent)


def test_existing_fallback_schema_is_unchanged(monkeypatch):
    agent = UserProfileAgent()

    async def fail_execute(**_kwargs):
        raise RuntimeError("simulated llm failure")

    monkeypatch.setattr(agent, "_execute", fail_execute)
    result = asyncio.run(agent.run(user_id="user001", context={}))

    assert isinstance(result, AgentResult)
    assert result.agent_name == "user_profile"
    assert result.success is False
    assert result.error == "simulated llm failure"
