"""Delegate copy generation; the enclosing Runtime always applies ResponseGuard."""
from models.schemas import MarketingCopyResult
from services.workflow_runtime_factory import WorkflowRuntimeError


class RealMarketingAdapter:
    def __init__(self, agent):
        if not callable(getattr(agent, 'run', None)):
            raise WorkflowRuntimeError('MARKETING_DEPENDENCY_INVALID', 'FACTORY',
                                       cause_code='AGENT_RUN_REQUIRED')
        self.agent = agent

    async def run(self, **kwargs):
        result = await self.agent.run(**kwargs)
        if not isinstance(result, MarketingCopyResult) or not result.success or result.degraded:
            raise WorkflowRuntimeError('MARKETING_UNAVAILABLE', 'MARKETING',
                                       cause_code=getattr(result, 'error_code', None) or 'INVALID_MARKETING_RESULT')
        return MarketingCopyResult.model_validate(result.model_dump())
