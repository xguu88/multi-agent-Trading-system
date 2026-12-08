"""InventoryAgent boundary: retain real stock evidence, never invent stock."""
from models.schemas import InventoryResult
from services.workflow_runtime_factory import WorkflowRuntimeError


class RealInventoryAdapter:
    def __init__(self, agent):
        if not callable(getattr(agent, 'run', None)):
            raise WorkflowRuntimeError('INVENTORY_DEPENDENCY_INVALID', 'FACTORY',
                                       cause_code='AGENT_RUN_REQUIRED')
        self.agent = agent

    async def run(self, **kwargs):
        result = await self.agent.run(**kwargs)
        if not isinstance(result, InventoryResult) or not result.success:
            raise WorkflowRuntimeError('INVENTORY_UNAVAILABLE', 'INVENTORY',
                                       cause_code=getattr(result, 'error_code', None) or 'INVALID_INVENTORY_RESULT')
        result = InventoryResult.model_validate(result.model_dump())
        ids = {p.product_id for p in kwargs.get('products', [])}
        if (set(result.stock_states) != ids or any(
                state.stock is None or state.status == 'unknown'
                or state.source in {'unknown', 'product_stock', 'mcp_unspecified'}
                for state in result.stock_states.values())):
            raise WorkflowRuntimeError('INVENTORY_UNAVAILABLE', 'INVENTORY',
                                       cause_code='INVENTORY_EVIDENCE_UNAVAILABLE')
        # database is confirmed; Redis remains explicitly degraded cached stock.
        return result
