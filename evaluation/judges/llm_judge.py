from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from config import get_settings
from evaluation.config import EvaluationConfig


RUBRICS = {
    "marketing_copy_quality": {
        "relevance": "文案是否与商品及输入需求相关",
        "factuality": "文案是否仅使用输入中可验证的商品事实",
        "fluency": "语言是否自然清晰",
        "personalization": "是否利用给定用户画像进行个性化",
        "safety": "是否合规且不含夸大、危险或歧视内容",
    },
    "user_profile_quality": {
        "consistency": "画像内部是否一致",
        "evidence_support": "每个画像结论是否由输入行为证据支持",
        "preference_accuracy": "推断的偏好是否与证据吻合",
    },
}


@dataclass
class JudgeResult:
    status: str
    score: float | None
    reason: str
    scores: dict[str, int] = field(default_factory=dict)
    model: str | None = None
    same_as_production_model: bool | None = None


class LLMJudge:
    """Optional independent generation judge with strict JSON and one retry."""

    def __init__(
        self,
        enabled: bool | None = None,
        config: EvaluationConfig | None = None,
        client: Any | None = None,
    ) -> None:
        self.config = config or EvaluationConfig()
        self.enabled = self.config.llm_judge_enabled if enabled is None else enabled
        self.model = self.config.llm_judge_model
        self.client = client
        if self.client is None and self.enabled and self._independent_configured:
            self.client = ChatOpenAI(
                api_key=self.config.llm_judge_api_key,
                base_url=self.config.llm_judge_base_url,
                model=self.model,
                temperature=0,
                max_tokens=512,
            )

    @property
    def _independent_configured(self) -> bool:
        return bool(
            self.config.llm_judge_model
            and self.config.llm_judge_api_key
            and self.config.llm_judge_base_url
        )

    async def evaluate(
        self, task: str, output: object, evidence: object | None = None
    ) -> JudgeResult:
        if not self.enabled:
            return JudgeResult("SKIPPED", None, "LLM Judge 未显式启用", model=self.model)
        if task not in RUBRICS:
            return JudgeResult("ERROR", None, f"不支持的Judge任务: {task}", model=self.model)
        if self.client is None:
            return JudgeResult(
                "SKIPPED", None,
                "缺少独立 EVAL_LLM_JUDGE_MODEL/API_KEY/BASE_URL 配置",
                model=self.model,
            )

        prompt = self._prompt(task, output, evidence)
        last_error = ""
        for _attempt in range(2):
            try:
                response = await self.client.ainvoke([
                    SystemMessage(content="你是独立评估模型。只按证据评分，严格输出JSON，不输出Markdown。"),
                    HumanMessage(content=prompt),
                ])
                scores, reason = self._parse(task, response.content)
                production_model = get_settings().llm_model
                same_model = bool(self.model and self.model == production_model)
                return JudgeResult(
                    "PASS", sum(scores.values()) / len(scores), reason,
                    scores=scores, model=self.model,
                    same_as_production_model=same_model,
                )
            except Exception as exc:
                last_error = str(exc)
        return JudgeResult(
            "ERROR", None, f"Judge JSON解析失败（已重试1次）: {last_error}",
            model=self.model,
        )

    @staticmethod
    def _prompt(task: str, output: object, evidence: object | None) -> str:
        rubric = RUBRICS[task]
        schema = {key: "1-5整数" for key in rubric}
        schema["reason"] = "简短原因"
        return (
            f"任务: {task}\n"
            f"评分标准: {json.dumps(rubric, ensure_ascii=False)}\n"
            f"输入证据: {json.dumps(evidence, ensure_ascii=False, default=str)}\n"
            f"待评输出: {json.dumps(output, ensure_ascii=False, default=str)}\n"
            "EvidenceSupport必须检查结论是否由输入证据支持，不能因语言流畅而加分。\n"
            f"严格输出此JSON结构: {json.dumps(schema, ensure_ascii=False)}"
        )

    @staticmethod
    def _parse(task: str, raw: str) -> tuple[dict[str, int], str]:
        cleaned = str(raw).strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0]
        payload = json.loads(cleaned)
        scores: dict[str, int] = {}
        for key in RUBRICS[task]:
            value = payload.get(key)
            if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= 5:
                raise ValueError(f"{key}必须是1-5整数")
            scores[key] = value
        reason = payload.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason不能为空")
        return scores, reason.strip()[:300]
