"""Sanitized, expected payload failures; unrelated program errors still propagate."""
import json

from pydantic import ValidationError

from models.memory_schemas import FeatureSnapshot


class MemoryPayloadError(ValueError):
    def __init__(self, code, domain):
        self.code = code
        self.domain = domain
        # Never retain raw JSON, rejected values or full Pydantic error messages.
        super().__init__(code)


def validate_memory_payload(value, model, domain, *, encoded=False):
    if encoded:
        if not isinstance(value, (str, bytes, bytearray)):
            raise MemoryPayloadError("MEMORY_SCHEMA_ERROR", domain)
        try:
            value = json.loads(value)
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise MemoryPayloadError("MEMORY_JSON_ERROR", domain) from None
    try:
        return model.model_validate(value)
    except ValidationError:
        raise MemoryPayloadError("MEMORY_SCHEMA_ERROR", domain) from None


def validate_feature_snapshot(value, user_id):
    snapshot = validate_memory_payload(value, FeatureSnapshot, "history")
    if snapshot.user_id != user_id:
        raise MemoryPayloadError("MEMORY_OWNER_MISMATCH", "history")
    return snapshot.model_dump(exclude={"schema_version": True,
        "explicit_preferences": {"schema_version"},
        "historical_behavior": {"schema_version"}})
