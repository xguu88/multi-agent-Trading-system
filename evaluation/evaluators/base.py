from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from evaluation.config import EvaluationConfig
from evaluation.models import SuiteResult


class BaseEvaluator(ABC):
    suite_name = "base"

    def __init__(self, config: EvaluationConfig | None = None) -> None:
        self.config = config or EvaluationConfig()

    def load_cases(self, filename: str) -> list[dict[str, Any]]:
        path = self.config.datasets_dir / filename
        return json.loads(path.read_text(encoding="utf-8"))

    async def evaluate(self, **kwargs: Any) -> SuiteResult:
        started = time.perf_counter()
        result = await self._evaluate(**kwargs)
        result.duration_ms = (time.perf_counter() - started) * 1000
        return result.finalize()

    @abstractmethod
    async def _evaluate(self, **kwargs: Any) -> SuiteResult: ...


def project_path(*parts: str) -> Path:
    return Path(__file__).resolve().parents[2].joinpath(*parts)
