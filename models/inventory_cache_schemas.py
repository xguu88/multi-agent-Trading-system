"""Redis v2 wire contract only; does not change SQLite or public Agent DTOs."""
from enum import Enum
from pydantic import BaseModel, ConfigDict, Field

# Redis Lua/cjson uses IEEE-754 doubles. Never round a SQLite int64 silently.
MAX_CACHE_INTEGER = 2**53 - 1


class InventoryCacheRecord(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')
    product_id: str = Field(min_length=1, max_length=64, pattern=r'^[A-Za-z0-9][A-Za-z0-9._-]*$')
    stock: int = Field(ge=0, le=MAX_CACHE_INTEGER)
    version: int = Field(ge=0, le=MAX_CACHE_INTEGER)
    updated_at: int = Field(ge=0, le=MAX_CACHE_INTEGER)


class InventoryUpdateStatus(str, Enum):
    APPLIED = 'APPLIED'
    DUPLICATE = 'DUPLICATE'
    VERSION_CONFLICT = 'VERSION_CONFLICT'
    STALE_REJECTED = 'STALE_REJECTED'
    CACHE_UNAVAILABLE = 'CACHE_UNAVAILABLE'
