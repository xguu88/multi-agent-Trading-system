"""Request-local context only, not a Prompt or a modified Intent."""
from pydantic import Field, model_validator
from models.query_intent_schema import ValidatedUserIntent
from .models import Contract, Identifier, ConversationContext, MemoryRecord, TaskContext, MemoryScope


class AgentContext(Contract):
    user_id: Identifier
    session_id: Identifier | None = None
    current_query: str = Field(min_length=1, max_length=2000)
    current_intent: ValidatedUserIntent | None = None
    conversation_context: ConversationContext | None = None
    user_profile: tuple[MemoryRecord, ...] | None = Field(default=None, max_length=64)
    task_context: TaskContext | None = None
    degraded: bool = False
    error_codes: tuple[str, ...] = ()
    omitted_records: int = Field(default=0, ge=0)
    memory_chars: int = Field(default=0, ge=0)

    @model_validator(mode='after')
    def ownership(self):
        check_context_ownership(self)
        if self.current_intent is not None and self.current_intent.raw_query != self.current_query:
            raise ValueError('CONTEXT_INTENT_QUERY_MISMATCH')
        return self


def check_context_ownership(context: AgentContext):
    if any(r.user_id != context.user_id or r.scope != MemoryScope.USER_PROFILE
           for r in context.user_profile or ()):
        raise ValueError('MEMORY_OWNER_MISMATCH')
    for part in (context.conversation_context, context.task_context):
        if part is not None and (part.user_id != context.user_id or part.session_id != context.session_id):
            raise ValueError('MEMORY_OWNER_MISMATCH')
