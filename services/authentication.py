"""Fail-closed opaque Bearer authentication for standalone deployments.

An operator binds high-entropy credentials to canonical users out of band.
No login/IdP is invented; registry changes require all workers to reload.
"""
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import hmac
from typing import Annotated, Literal

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, StrictStr, TypeAdapter, ValidationError, field_validator

from config import get_settings


class CredentialRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    token_sha256: StrictStr = Field(pattern=r"^[0-9a-f]{64}$")
    user_id: StrictStr = Field(min_length=1, max_length=64)
    roles: list[Literal["user", "admin"]] = Field(min_length=1, max_length=2)
    expires_at: datetime

    @field_validator("expires_at")
    @classmethod
    def aware_expiry(cls, value):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("expiry must include timezone")
        return value


class Principal(BaseModel):
    model_config = ConfigDict(frozen=True)
    user_id: str
    roles: frozenset[Literal["user", "admin"]]


bearer = HTTPBearer(auto_error=False, scheme_name="OperatorBearer",
    description="Operator-issued opaque credential; subject and roles are server configured.")
records_adapter = TypeAdapter(list[CredentialRecord])


@lru_cache(maxsize=1)
def _records(raw: str) -> tuple[CredentialRecord, ...]:
    # Bounded configuration, not a client-controlled registry.
    if len(raw) > 65536:
        raise ValueError("registry exceeds limit")
    records = records_adapter.validate_json(raw)
    if len(records) > 256 or len({r.token_sha256 for r in records}) != len(records):
        raise ValueError("invalid registry")
    return tuple(records)


async def get_principal(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> Principal:
    def unauthorized():
        return HTTPException(401, detail={"error_code": "AUTHENTICATION_REQUIRED"},
                             headers={"WWW-Authenticate": "Bearer"})
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise unauthorized()
    token = credentials.credentials
    if not 43 <= len(token) <= 512 or any(c.isspace() for c in token):
        raise unauthorized()
    try:
        records = _records(get_settings().auth_credentials.get_secret_value())
    except (ValidationError, ValueError):
        # Never expose rejected registry values, hashes or principal identifiers.
        raise HTTPException(503, detail={"error_code": "AUTH_CONFIGURATION_INVALID"}) from None
    if not records:
        raise HTTPException(503, detail={"error_code": "AUTH_NOT_CONFIGURED"})
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    matched = None
    for record in records:
        if hmac.compare_digest(record.token_sha256, digest):
            matched = record
    if matched is None or matched.expires_at <= datetime.now(timezone.utc):
        raise unauthorized()
    return Principal(user_id=matched.user_id, roles=frozenset(matched.roles))


Authenticated = Annotated[Principal, Depends(get_principal)]


def require_owner(principal: Principal, user_id: str) -> None:
    # Admin does not implicitly impersonate a user. No delegation API exists.
    if principal.user_id != user_id:
        raise HTTPException(403, detail={"error_code": "RESOURCE_FORBIDDEN"})


async def require_admin(principal: Authenticated) -> Principal:
    if "admin" not in principal.roles:
        raise HTTPException(403, detail={"error_code": "ADMIN_REQUIRED"})
    return principal
