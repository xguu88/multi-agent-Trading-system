"""Independent versioned Redis protocol. No worker, DB access or legacy fallback."""
from __future__ import annotations

import time
from collections.abc import Callable
from typing import Literal, Protocol
from pydantic import ValidationError
from redis.exceptions import RedisError
import structlog
from models.inventory_cache_schemas import InventoryCacheRecord, InventoryUpdateStatus

logger = structlog.get_logger()

# One EVAL owns both comparison and publication. Python never GETs before SET.
# Persist the original Python JSON, not cjson.encode (which may round numbers).
UPDATE_INVENTORY_V2_LUA = r"""
local key = KEYS[1]
local raw = ARGV[1]
local max_integer = 9007199254740991
local function decode_record(value, product_id)
    if type(value) ~= 'string' or string.len(value) > 4096 then return nil end
    local ok, record = pcall(cjson.decode, value)
    if not ok or type(record) ~= 'table' then return nil end
    if type(record.product_id) ~= 'string' then return nil end
    if string.len(record.product_id) > 64 or not string.match(record.product_id, '^[A-Za-z0-9][A-Za-z0-9._%-]*$') then return nil end
    if product_id and record.product_id ~= product_id then return nil end
    local count = 0
    for field, _ in pairs(record) do
        if field ~= 'product_id' and field ~= 'stock' and field ~= 'version' and field ~= 'updated_at' then return nil end
        count = count + 1
    end
    if count ~= 4 then return nil end
    for _, field in ipairs({'stock', 'version', 'updated_at'}) do
        local number = record[field]
        if type(number) ~= 'number' or number < 0 or number > max_integer or number ~= math.floor(number) then return nil end
        -- Canonical integer wire values only, not fractions/exponents or strings.
        local integer_text = string.match(value, '"' .. field .. '"%s*:%s*(%d+)%s*[,}]')
        if not integer_text or tonumber(integer_text) ~= number then return nil end
    end
    return record
end
local incoming = decode_record(raw, nil)
if not incoming or key ~= 'inventory:v2:' .. incoming.product_id then return 'CACHE_UNAVAILABLE' end
local existing = redis.call('GET', key)
if existing then
    local current = decode_record(existing, incoming.product_id)
    if not current then return 'CACHE_UNAVAILABLE' end
    if incoming.version < current.version then return 'STALE_REJECTED' end
    if incoming.version == current.version then
        if incoming.stock == current.stock then return 'DUPLICATE' end
        return 'VERSION_CONFLICT'
    end
end
redis.call('SET', key, raw)
return 'APPLIED'
"""


class RedisInventoryV2Client(Protocol):
    async def eval(self, script: str, numkeys: int, *args: str) -> str | bytes: ...
    async def get(self, key: str) -> str | bytes | None: ...


class CacheProtocolError(ValueError):
    """Safe protocol error classification, never includes the raw cache record."""


class RedisInventoryV2Service:
    """Caller supplies a client; constructing this service cannot connect Redis."""
    def __init__(self, redis_client: RedisInventoryV2Client,
                 clock_ms: Callable[[], int] | None = None):
        self.redis = redis_client
        self.clock_ms = clock_ms or (lambda: time.time_ns() // 1_000_000)

    @staticmethod
    def _key(product_id: str) -> str:
        # Reuse the explicit identifier contract; no inventory fact is fabricated.
        InventoryCacheRecord(product_id=product_id, stock=0, version=0, updated_at=0)
        return 'inventory:v2:' + product_id

    @staticmethod
    def _unavailable(operation: str, exc: Exception) -> InventoryUpdateStatus:
        logger.warning('redis_inventory_v2.unavailable', operation=operation,
                       error_code='CACHE_UNAVAILABLE', error_type=type(exc).__name__)
        return InventoryUpdateStatus.CACHE_UNAVAILABLE

    async def update_inventory_v2(self, product_id: str, stock: int,
                                  version: int) -> InventoryUpdateStatus:
        # Caller/input errors propagate, rather than pretending Redis is offline.
        record = InventoryCacheRecord(product_id=product_id, stock=stock,
                                      version=version, updated_at=self.clock_ms())
        try:
            result = await self.redis.eval(UPDATE_INVENTORY_V2_LUA, 1,
                                          self._key(product_id), record.model_dump_json())
            if isinstance(result, bytes): result = result.decode('ascii')
            if not isinstance(result, str): raise CacheProtocolError('INVALID_UPDATE_RESPONSE')
            try:
                status = InventoryUpdateStatus(result)
            except ValueError:
                raise CacheProtocolError('INVALID_UPDATE_RESPONSE') from None
            if status == InventoryUpdateStatus.CACHE_UNAVAILABLE:
                return self._unavailable('update', CacheProtocolError('INVALID_CACHE_RECORD'))
            return status
        except (RedisError, ConnectionError, TimeoutError, UnicodeError, CacheProtocolError) as exc:
            return self._unavailable('update', exc)

    async def get_inventory_v2(self, product_id: str) -> InventoryCacheRecord | None | Literal[InventoryUpdateStatus.CACHE_UNAVAILABLE]:
        key = self._key(product_id)
        try:
            value = await self.redis.get(key)
            if value is None: return None
            if not isinstance(value, (str, bytes)) or len(value) > 4096:
                raise CacheProtocolError('INVALID_CACHE_RECORD')
            record = InventoryCacheRecord.model_validate_json(value)
            if record.product_id != product_id:
                raise CacheProtocolError('CACHE_PRODUCT_MISMATCH')
            return record
        except (RedisError, ConnectionError, TimeoutError, UnicodeError, ValidationError, CacheProtocolError) as exc:
            return self._unavailable('get', exc)
