"""Provider-neutral injection boundary. No SDK, credentials or real transport."""
import json
from abc import ABC, abstractmethod
from copy import deepcopy


class LLMJSONError(ValueError):
    """Provider adapter could not decode a JSON response."""


class LLMAPIError(RuntimeError):
    """Provider adapters must normalize known remote API failures to this type."""


class LLMClient(ABC):
    @abstractmethod
    async def generate_json(self, system_prompt: str, user_prompt: str) -> dict:
        """Return decoded JSON; raise LLMJSONError/LLMAPIError/TimeoutError.

        Implementations must not hide retries. This stage supplies no real client.
        """


class FakeLLMClient(LLMClient):
    """Deterministic offline fixture; records counts, never prompts or queries."""
    def __init__(self, response=None, *, error: Exception | None = None):
        self.response, self.error, self.call_count = response, error, 0

    async def generate_json(self, system_prompt: str, user_prompt: str) -> dict:
        self.call_count += 1
        if self.error is not None:
            raise self.error
        if isinstance(self.response, str):
            try:
                return json.loads(self.response)
            except json.JSONDecodeError as exc:
                raise LLMJSONError('LLM_JSON_INVALID') from exc
        return deepcopy(self.response)
