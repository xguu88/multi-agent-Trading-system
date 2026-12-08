"""Typed isolated policy batch; legacy Agent source mapping is explicit."""
from pydantic import BaseModel, ConfigDict, Field, model_validator
from models.inventory_read_schemas import InventoryReadResult


class InventoryCacheReadiness(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    cache_ready: bool = False
    rebuilding: bool = False


class BatchInventoryReadItem(InventoryReadResult):
    available: bool

    @model_validator(mode='after')
    def availability_matches_stock(self):
        if self.available != (self.stock is not None and self.stock > 0):
            raise ValueError('BATCH_AVAILABILITY_INVALID')
        return self


class BatchInventoryReadResult(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    items: tuple[BatchInventoryReadItem, ...] = Field(max_length=100)

    @model_validator(mode='after')
    def unique_ids(self):
        if len({item.product_id for item in self.items}) != len(self.items):
            raise ValueError('BATCH_DUPLICATE_PRODUCT_ID')
        return self

    @property
    def stocks(self) -> dict[str, int | None]:
        return {item.product_id: item.stock for item in self.items}

    @property
    def sources(self) -> dict[str, str]:
        # Preserve existing StockState contract without expanding public DTOs.
        return {item.product_id: ('unknown' if item.stock is None else
                'database' if item.source == 'SQLITE' else 'redis')
                for item in self.items}

    @property
    def degraded(self) -> bool:
        return any(item.degraded for item in self.items)
