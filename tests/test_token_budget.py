"""Stage 6 production token-budget regression tests."""

from langchain_core.messages import HumanMessage

from agents.marketing_copy_agent import MarketingCopyAgent
from agents.user_profile_agent import UserProfileAgent


def _payload(agent) -> dict:
    return agent.llm._get_request_payload([HumanMessage(content="budget probe")])


def test_user_profile_production_budget_is_256():
    payload = _payload(UserProfileAgent())

    assert payload["extra_body"] == {
        "thinking": {"type": "disabled"},
        "max_tokens": 256,
    }
    assert "max_completion_tokens" not in payload


def test_marketing_copy_production_budget_is_512():
    payload = _payload(MarketingCopyAgent())

    assert payload["extra_body"] == {
        "thinking": {"type": "disabled"},
        "max_tokens": 512,
    }
    assert "max_completion_tokens" not in payload
