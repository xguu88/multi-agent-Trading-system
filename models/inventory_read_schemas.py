"""Isolated v2 read contract, not part of Agent/API response schemas."""
from enum import Enum
from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

InventoryProductId = Annotated[str, Field(min_length=1, max_length=64,
                                         pattern=r'^[A-Za-z0-9][A-Za-z0-9._-]*$')]
SQLiteInventoryInteger = Annotated[int, Field(ge=0, le=2**63-1)]


class InventoryReadStatus(str, Enum):
    READY = 'READY'
    REBUILDING = 'REBUILDING'
    STALE = 'STALE'
    CACHE_UNAVAILABLE = 'CACHE_UNAVAILABLE'
    SQL_ONLY = 'SQL_ONLY'


class InventoryAuthoritySnapshot(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    product_id: InventoryProductId
    stock: SQLiteInventoryInteger
    version: SQLiteInventoryInteger


class InventoryReadResult(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True)
    product_id: InventoryProductId
    stock: SQLiteInventoryInteger | None
    status: InventoryReadStatus
    source: Literal['SQLITE', 'REDIS_V2']
    sqlite_version: SQLiteInventoryInteger | None
    cache_version: SQLiteInventoryInteger | None = None
    authoritative_confirmed: bool
    degraded: bool = False
    error_code: str | None = Field(default=None, pattern=r'^[A-Z][A-Z0-9_]{0,63}$')

    @property
    def cache_ahead(self) -> bool:
        return (self.cache_version is not None and self.sqlite_version is not None
                and self.cache_version > self.sqlite_version)

    @model_validator(mode='after')
    def consistent_provenance(self):
        if self.stock is None:
            if (self.sqlite_version is not None or self.source != 'SQLITE'
                    or self.status != InventoryReadStatus.SQL_ONLY
                    or self.authoritative_confirmed or not self.degraded
                    or self.error_code != 'INVENTORY_AUTHORITY_NOT_FOUND'):
                raise ValueError('READ_RESULT_UNKNOWN_INVALID')
        elif self.sqlite_version is None:
            raise ValueError('READ_RESULT_AUTHORITY_VERSION_REQUIRED')
        elif self.source == 'REDIS_V2':
            if (self.status != InventoryReadStatus.READY or self.authoritative_confirmed
                    or self.cache_version is None or self.cache_version < self.sqlite_version):
                raise ValueError('READ_RESULT_CACHE_PROVENANCE_INVALID')
        elif self.status == InventoryReadStatus.READY or not self.authoritative_confirmed:
            raise ValueError('READ_RESULT_SQL_PROVENANCE_INVALID')
        return self
