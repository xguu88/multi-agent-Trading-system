"""DeepSeek-compatible token limit request configuration tests."""

from __future__ import annotations

from langchain_core.messages import HumanMessage

from agents.marketing_copy_agent import MarketingCopyAgent
from agents.product_rec_agent import ProductRecAgent
from agents.user_profile_agent import UserProfileAgent


def _payload(agent) -> dict:
    return agent.llm._get_request_payload([HumanMessage(content="token probe")])


def test_user_profile_uses_only_deepseek_max_tokens_with_reduced_budget():
    payload = _payload(UserProfileAgent())

    assert payload["extra_body"]["max_tokens"] == 256
    assert "max_completion_tokens" not in payload
    assert payload["extra_body"]["thinking"] == {"type": "disabled"}


def test_marketing_copy_uses_only_deepseek_max_tokens_with_reduced_budget():
    payload = _payload(MarketingCopyAgent())

    assert payload["extra_body"]["max_tokens"] == 512
    assert "max_completion_tokens" not in payload
    assert payload["extra_body"]["thinking"] == {"type": "disabled"}


def test_other_agent_token_configuration_is_unchanged():
    payload = _payload(ProductRecAgent())

    assert payload["max_completion_tokens"] == 512
    assert "max_tokens" not in payload.get("extra_body", {})
    assert "thinking" not in payload.get("extra_body", {})


def test_agent_result_schemas_are_unchanged():
    profile = UserProfileAgent()._parse_profile(
        "user001",
        '{"segments":["active"],"preferred_categories":["手机"],'
        '"price_range":[0,5000],"rfm_score":{},"real_time_tags":{}}',
    )
    copies = MarketingCopyAgent()._parse_copies(
        '[{"product_id":"P001","copy":"适合日常使用的商品文案"}]'
    )

    assert profile.user_id == "user001"
    assert profile.price_range == (0.0, 5000.0)
    assert copies == [{"product_id": "P001", "copy": "适合日常使用的商品文案"}]
