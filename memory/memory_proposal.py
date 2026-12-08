"""Untrusted updates must match separately supplied, trusted source evidence."""
from pydantic import Field
from .models import (Contract, Identifier, MemoryScope, MemorySource, MemoryKey, MemoryValue, Timestamp)


class MemoryUpdateProposal(Contract):
    user_id: Identifier
    scope: MemoryScope
    session_id: Identifier | None = None
    task_id: Identifier | None = None
    key: MemoryKey
    value: MemoryValue
    source: MemorySource
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)
    reason: str = Field(min_length=1, max_length=256)
    evidence_id: Identifier


class MemoryWriteEvidence(Contract):
    """Server-collected evidence, NOT a client/LLM attestation mechanism.

    max_scope and explicit_durable must be decided by a trusted collector.
    This module neither parses natural language nor proves these assertions.
    """
    evidence_id: Identifier
    user_id: Identifier
    source: MemorySource
    max_scope: MemoryScope
    explicit_durable: bool = False
    session_id: Identifier | None = None
    task_id: Identifier | None = None
    key: MemoryKey
    value: MemoryValue
    observed_at: Timestamp
    confidence: float = Field(default=1.0, ge=0, le=1, allow_inf_nan=False)


class MemoryExtractor:
    """Pure projection of already typed source facts; no LLM/NLP or inference."""
    def extract(self, evidence: MemoryWriteEvidence) -> MemoryUpdateProposal:
        evidence = MemoryWriteEvidence.model_validate(evidence.model_dump())
        return MemoryUpdateProposal(user_id=evidence.user_id, scope=evidence.max_scope,
            session_id=evidence.session_id, task_id=evidence.task_id, key=evidence.key,
            value=evidence.value.model_copy(deep=True), source=evidence.source, confidence=evidence.confidence,
            reason='DIRECT_SOURCE_FACT', evidence_id=evidence.evidence_id)
