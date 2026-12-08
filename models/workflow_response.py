"""Internal lifecycle contracts, not the existing FastAPI response DTO."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from models.schemas import Product, PublicMarketingCopy, StockState
from models.workflow_execution_context import WorkflowExecutionContext

WorkflowMemoryStatus = Literal['NOT_LOADED', 'NO_MEMORY', 'COLD_START', 'LOADED', 'UPDATE_PENDING']


class MemoryUpdateEvent(BaseModel):
    """Unbound request-local proposal: no persistence or identity authorization."""
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True, revalidate_instances='always')
    event_id: str = Field(min_length=1, max_length=64)
    event_type: Literal['recommendation_summary'] = 'recommendation_summary'
    query: str = Field(min_length=1, max_length=2000)
    product_ids: list[str] = Field(default_factory=list, max_length=20)

    @model_validator(mode='after')
    def unique_nonblank_ids(self):
        if not self.query.strip() or any(not pid.strip() for pid in self.product_ids):
            raise ValueError('WORKFLOW_MEMORY_EVENT_EMPTY_TEXT')
        if len(self.product_ids) != len(set(self.product_ids)):
            raise ValueError('WORKFLOW_MEMORY_EVENT_DUPLICATE_IDS')
        return self


class WorkflowResponse(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True, revalidate_instances='always')
    products: list[Product] = Field(default_factory=list, max_length=20)
    marketing: list[PublicMarketingCopy] = Field(default_factory=list, max_length=20)
    inventory_status: dict[str, StockState] = Field(default_factory=dict)
    strategy: Literal['relevance', 'value'] | None = None
    context: WorkflowExecutionContext = Field(default_factory=WorkflowExecutionContext)
    memory_status: WorkflowMemoryStatus = 'NOT_LOADED'
    exposure_pending: bool = False

    @property
    def marketing_content(self):
        return self.marketing

    @model_validator(mode='after')
    def consistent_response(self):
        ids = [product.product_id for product in self.products]
        copy_ids = [copy.product_id for copy in self.marketing]
        if len(ids) != len(set(ids)) or len(copy_ids) != len(set(copy_ids)) or set(ids) != set(copy_ids):
            raise ValueError('WORKFLOW_RESPONSE_PRODUCT_COPY_MISMATCH')
        if not set(ids) <= set(self.inventory_status):
            raise ValueError('WORKFLOW_RESPONSE_STOCK_STATUS_MISSING')
        if any(self.inventory_status[pid].status == 'out_of_stock' for pid in ids):
            raise ValueError('WORKFLOW_RESPONSE_OUT_OF_STOCK_PRODUCT')
        if self.strategy != self.context.strategy or self.exposure_pending != self.context.exposure_pending:
            raise ValueError('WORKFLOW_RESPONSE_CONTEXT_MISMATCH')
        return self
