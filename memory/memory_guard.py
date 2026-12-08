"""Side-effect-free review. No source inference and no persistence receipts."""
from dataclasses import dataclass
from pydantic import ValidationError, TypeAdapter
from services.authentication import Principal
from .models import MemoryRecord, MemoryScope, MemorySource, Identifier
from .memory_proposal import MemoryUpdateProposal, MemoryWriteEvidence


@dataclass(frozen=True)
class MemoryGuardResult:
    success: bool
    approved_record: MemoryRecord | None = None
    error_code: str | None = None
    stage: str = 'MEMORY'


class MemoryGuard:
    def validate(self, proposal, evidence, principal: Principal, *, expire_at: float) -> MemoryGuardResult:
        def deny(code): return MemoryGuardResult(False, error_code=code)
        try:
            proposal = MemoryUpdateProposal.model_validate(
                proposal.model_dump() if isinstance(proposal, MemoryUpdateProposal) else proposal)
            evidence = MemoryWriteEvidence.model_validate(evidence.model_dump())
        except ValidationError:
            return deny('MEMORY_PROPOSAL_INVALID')
        if not isinstance(principal, Principal):
            return deny('MEMORY_IDENTITY_REQUIRED')
        try:
            TypeAdapter(Identifier).validate_python(principal.user_id, strict=True)
        except ValidationError:
            return deny('MEMORY_IDENTITY_REQUIRED')
        if proposal.user_id != principal.user_id or evidence.user_id != principal.user_id:
            return deny('MEMORY_OWNER_MISMATCH')
        if proposal.confidence > evidence.confidence:
            return deny('MEMORY_CONFIDENCE_ESCALATION')
        if (proposal.evidence_id != evidence.evidence_id or proposal.source != evidence.source or
            proposal.key != evidence.key or proposal.value != evidence.value or
            proposal.session_id != evidence.session_id or proposal.task_id != evidence.task_id):
            return deny('MEMORY_SOURCE_MISMATCH')
        priority = {MemoryScope.TASK: 0, MemoryScope.SESSION: 1, MemoryScope.USER_PROFILE: 2}
        if priority[proposal.scope] > priority[evidence.max_scope]:
            return deny('MEMORY_SCOPE_ESCALATION')
        preferences = proposal.key not in {'recent_behavior', 'recommendation_summary', 'need', 'feedback'}
        if proposal.key == 'risk_preference': return deny('MEMORY_HIGH_RISK_INFERENCE')
        if preferences and proposal.source != MemorySource.USER_EXPLICIT:
            return deny('MEMORY_INFERRED_PREFERENCE_FORBIDDEN')
        if proposal.scope == MemoryScope.USER_PROFILE and preferences and not evidence.explicit_durable:
            return deny('MEMORY_DURABILITY_UNPROVEN')
        if proposal.key in {'recent_behavior', 'recommendation_summary'} and proposal.source != MemorySource.SYSTEM_OBSERVED:
            return deny('MEMORY_SOURCE_MISMATCH')
        if proposal.key == 'feedback' and proposal.source != MemorySource.USER_FEEDBACK:
            return deny('MEMORY_SOURCE_MISMATCH')
        if not proposal.reason.strip(): return deny('MEMORY_PROPOSAL_INVALID')
        try:
            record = MemoryRecord(id=proposal.evidence_id, user_id=proposal.user_id, scope=proposal.scope,
                session_id=proposal.session_id, task_id=proposal.task_id, key=proposal.key,
                value=proposal.value, source=proposal.source, confidence=proposal.confidence,
                created_at=evidence.observed_at, expire_at=expire_at)
        except ValidationError:
            return deny('MEMORY_PROPOSAL_INVALID')
        return MemoryGuardResult(True, approved_record=record)
