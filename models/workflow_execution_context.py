"""Internal execution context; pending exposure is NOT a saved exposure."""
from pydantic import field_validator

from models.query_workflow_context import QueryWorkflowContext


class WorkflowExecutionContext(QueryWorkflowContext):
    exposure_pending: bool = False

    @field_validator('user_profile', mode='before')
    @classmethod
    def recheck_profile(cls, value):
        # Existing UserProfile permits instance reuse. Recheck copied/mutated
        # profiles at this new internal boundary without changing public models.
        from models.schemas import UserProfile
        if isinstance(value, UserProfile):
            return UserProfile.model_validate(value.model_dump())
        return value


def validate_execution_context(value: QueryWorkflowContext) -> WorkflowExecutionContext:
    """Upgrade legitimate Stage 5.7 contexts without dropping any fields."""
    if not isinstance(value, QueryWorkflowContext):
        raise ValueError('WORKFLOW_TYPED_CONTEXT_REQUIRED')
    return WorkflowExecutionContext.model_validate(value.model_dump(warnings=False))
