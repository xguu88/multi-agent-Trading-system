"""Isolated Query Understanding Agent: validation + existing Parser, no I/O."""
from __future__ import annotations

from traceback import extract_tb

from pydantic import ValidationError

from models.query_intent_schema import (
    ClarificationResult, NaturalLanguageRequest, ValidatedUserIntent,
)
from models.schemas import AgentResult
from services.query_parser import QueryParser

from .base_agent import BaseAgent, logger


class QueryBoundaryError(ValueError):
    """Known boundary failure with safe machine code, never raw input/errors."""
    def __init__(self, code: str, error_type: str):
        self.code = code
        self.error_type = error_type
        super().__init__(code)


class UserQueryAgent(BaseAgent):
    def __init__(self, parser: QueryParser | None = None):
        # BaseAgent.max_retries actually counts attempts: 1 means no repeat.
        # Pure bounded CPU parsing needs no external-client or deadline setup.
        super().__init__(name='user_query', max_retries=1)
        self.parser = parser if parser is not None else QueryParser()

    @staticmethod
    def _validate_request(request) -> NaturalLanguageRequest:
        if isinstance(request, NaturalLanguageRequest):
            payload = request.model_dump(warnings=False)
        elif isinstance(request, dict):
            payload = request
        else:
            raise QueryBoundaryError('QUERY_PARSE_FAILED', 'InvalidRequestType')
        try:
            # Revalidate model_construct/model_copy too; types alone are not proof.
            return NaturalLanguageRequest.model_validate(payload)
        except ValidationError as exc:
            errors = exc.errors(include_input=False, include_context=False)
            message = payload.get('message')
            if any(e['loc'] == ('message',) and e['type'] == 'string_too_long' for e in errors):
                code = 'QUERY_TOO_LONG'
            elif isinstance(message, str) and not message.strip():
                code = 'QUERY_EMPTY'
            else:
                code = 'QUERY_PARSE_FAILED'
            raise QueryBoundaryError(code, 'ValidationError') from exc

    async def _execute(self, **kwargs) -> AgentResult:
        if set(kwargs) != {'request'}:
            raise QueryBoundaryError('QUERY_PARSE_FAILED', 'InvalidAgentArguments')
        request = self._validate_request(kwargs['request']) #
        try:
            value = self.parser.parse(request.message)
            if not isinstance(value, ValidatedUserIntent):
                raise QueryBoundaryError('QUERY_PARSE_FAILED', 'InvalidParserResult')
            # Preserve ClarificationResult.reason instead of validating as its
            # base. Also recheck mutable nested fields before publishing intent.
            model = ClarificationResult if isinstance(value, ClarificationResult) else ValidatedUserIntent
            value = model.model_validate(value.model_dump(warnings=False))
        except ValidationError as exc:
            raise QueryBoundaryError('QUERY_PARSE_FAILED', 'ValidationError') from exc
        # Stage 5.3 has no Memory resolver; Parser cannot rewrite either query.
        if value.raw_query != request.message or value.effective_query != request.message:
            raise QueryBoundaryError('QUERY_PARSE_FAILED', 'QueryIdentityMismatch')
        if value.needs_clarification:
            # Parsing completed with an explicit clarification outcome; this
            # success does not authorize recommendation or any business action.
            return AgentResult(agent_name=self.name, success=True, degraded=False,
                confidence=0.0, error_code='QUERY_NEEDS_CLARIFICATION',
                data={'intent': value})
        return AgentResult(agent_name=self.name, success=True,
                           confidence=value.confidence, data={'intent': value})

    def _fallback(self, latency_ms: float, exc: Exception) -> AgentResult:
        # Keep the inherited lifecycle. Its exception boundary receives the real
        # exception, then this hook publishes a stable code, never an empty intent
        # or raw exception text. Log locations/type, not query, locals or message.
        known = isinstance(exc, QueryBoundaryError)
        code = exc.code if known else 'QUERY_PARSE_FAILED'
        cause = exc.__cause__ if known and exc.__cause__ is not None else exc
        error_type = exc.error_type if known else type(exc).__name__
        frames = [
            {'file': frame.filename.replace('\\', '/').rsplit('/', 1)[-1],
             'function': frame.name, 'line': frame.lineno}
            for frame in extract_tb(cause.__traceback__)[-8:]
        ]
        logger.error('user_query.boundary_failed', agent=self.name,
                     error_code=code, error_type=error_type, frames=frames)
        messages = {
            'QUERY_EMPTY': 'Query is empty or blank',
            'QUERY_TOO_LONG': 'Query exceeds the character limit',
            'QUERY_PARSE_FAILED': 'Query input or parser output is invalid',
        }
        return AgentResult(agent_name=self.name, success=False, degraded=True,
            latency_ms=latency_ms, confidence=0.0, error_code=code,
            error=messages[code], data={'error_type': error_type})
