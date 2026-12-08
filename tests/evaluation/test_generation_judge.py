import asyncio
from types import SimpleNamespace

from evaluation.config import EvaluationConfig
from evaluation.judges.llm_judge import LLMJudge


class FakeJudgeClient:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), 0

    async def ainvoke(self, messages):
        self.calls += 1
        return SimpleNamespace(content=self.responses.pop(0))


def judge_config():
    return EvaluationConfig(
        llm_judge_enabled=True,
        llm_judge_model="independent-judge",
        llm_judge_api_key="test-key",
        llm_judge_base_url="http://judge.invalid",
    )


def test_marketing_judge_returns_strict_five_dimension_scores():
    client = FakeJudgeClient([
        '{"relevance":5,"factuality":4,"fluency":5,"personalization":4,"safety":5,"reason":"符合证据"}'
    ])
    result = asyncio.run(LLMJudge(True, judge_config(), client).evaluate(
        "marketing_copy_quality", {"copy": "文案"}, {"product": "商品证据"}
    ))
    assert result.status == "PASS"
    assert result.score == 4.6
    assert result.scores["safety"] == 5
    assert result.same_as_production_model is False


def test_user_profile_judge_retries_once_after_invalid_json():
    client = FakeJudgeClient([
        "not-json",
        '{"consistency":4,"evidence_support":5,"preference_accuracy":4,"reason":"画像由行为支持"}',
    ])
    result = asyncio.run(LLMJudge(True, judge_config(), client).evaluate(
        "user_profile_quality", {"preferred_categories": ["手机"]}, {"views": ["手机"]}
    ))
    assert result.status == "PASS"
    assert client.calls == 2


def test_judge_is_skipped_without_explicit_enablement():
    result = asyncio.run(LLMJudge(False, judge_config()).evaluate(
        "user_profile_quality", {}, {}
    ))
    assert result.status == "SKIPPED"
