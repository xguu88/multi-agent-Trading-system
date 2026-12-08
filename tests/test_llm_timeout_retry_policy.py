from __future__ import annotations

import asyncio

import pytest

from agents.base_agent import BaseAgent
from agents.marketing_copy_agent import MarketingCopyAgent
from agents.user_profile_agent import UserProfileAgent
from models.schemas import AgentResult
from scripts.diagnose_llm_timeout_retry import POLICIES, run_case


@pytest.mark.parametrize(
    ("scenario", "success", "attempts"),
    [
        ("normal", True, 1),
        ("401", False, 1),
        ("403", False, 1),
        ("400", False, 1),
        ("429", False, 2),
        ("429_recover", True, 2),
        ("500", False, 2),
        ("500_recover", True, 2),
        ("connect_timeout", False, 2),
        ("read_timeout", False, 2),
    ],
)
def test_selected_sdk_retry_policy(scenario: str, success: bool, attempts: int) -> None:
    result = asyncio.run(run_case(POLICIES["B"], scenario))

    assert result["success"] is success
    assert result["http_attempts"] == attempts
    assert result["agent_attempts"] == 1
    assert result["agent_retry_count"] == 0
    assert result["http_attempts"] <= 2
    if not success:
        assert result["fallback"]["success"] is False
        assert result["fallback"]["agent_name"] == "diagnostic_llm"


@pytest.mark.parametrize("agent_type", [UserProfileAgent, MarketingCopyAgent])
def test_production_agents_use_bounded_timeout_and_single_retry_owner(agent_type) -> None:
    agent = agent_type()
    sdk_client = agent.llm.root_async_client
    timeout = sdk_client.timeout

    # One optional validation-repair call owns retries now; SDK never multiplies it.
    assert sdk_client.max_retries == 0
    assert timeout.connect == 2.0
    assert timeout.read == 8.0
    assert timeout.write == 8.0
    assert timeout.pool == 2.0
    # BaseAgent's existing max_retries field means total attempts, so 1 is zero retries.
    assert agent.max_retries == 1
    assert agent.enforce_timeout is True


class _SlowAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__(name="slow", timeout=0.01, max_retries=1, enforce_timeout=True)
        self.attempts = 0

    async def _execute(self, **kwargs) -> AgentResult:
        self.attempts += 1
        await asyncio.sleep(1)
        return AgentResult(agent_name=self.name, success=True)


def test_agent_deadline_returns_legal_failure_without_retry() -> None:
    agent = _SlowAgent()

    result = asyncio.run(agent.run())

    assert result.success is False
    assert result.agent_name == "slow"
    assert result.confidence == 0.0
    assert result.error == "TimeoutError"
    assert agent.attempts == 1
