"""Read-only Step10 projection and opt-in, conservative Memory admission.

No MemoryStore.features/prepare, no profile generation, no Planner/Runtime.
QueryParser is used only to ground current hard assertions, never as fallback.
"""
import time
from dataclasses import dataclass
from pydantic import ValidationError

from memory.models import MemoryRecord, MemoryScope, MemorySource, TermsValue, ConversationContext
from models.intent_context import (IntentContext, ProfileIntentMemory, SessionIntentMemory,
    PreviousCandidate, IntentMemoryMetadata, IntentMemoryError)
from models.query_intent_schema import NaturalLanguageRequest
from models.llm_intent_schema import LLMIntentProposal
from models.intent_guard_result import IntentGuardResult
from services.authentication import Principal
from services.memory_validation import MemoryPayloadError
from memory.models import MemoryLayerError
from services.intent_guard import IntentGuard
from services.query_parser import QueryParser


def _assemble(user_id, session_id, query, metas, session=None, *, degraded=False, errors=()):
    values = {key: tuple(dict.fromkeys(v for m in metas if m.field == key for v in m.values))
              for key in ('preferred_categories', 'preferred_brands', 'soft_preferences')}
    profile = ProfileIntentMemory(**values) if any(values.values()) else None
    fields = {m.field for m in metas}
    if session is not None:
        session = SessionIntentMemory(previous_query=session.previous_query if 'session_query' in fields else None,
            previous_candidates=session.previous_candidates if 'session_candidates' in fields else (),
            previous_intent_summary=session.previous_intent_summary if 'session_summary' in fields else None)
        if session.previous_query is None and not session.previous_candidates and session.previous_intent_summary is None:
            session = None
    return IntentContext(user_id=user_id, session_id=session_id, current_query=query,
        user_profile_memory=profile, session_memory=session, memory_metadata=tuple(metas),
        degraded=degraded, error_codes=tuple(dict.fromkeys(errors)))


def prepare_intent_context(context, request, *, clock=time.time):
    if not isinstance(context, IntentContext): raise IntentMemoryError('INTENT_MEMORY_CONTEXT_INVALID')
    try:
        context = IntentContext.model_validate(context.model_dump())
    except ValidationError:
        raise IntentMemoryError('INTENT_MEMORY_CONTEXT_INVALID') from None
    if context.current_query != request.message:
        raise IntentMemoryError('INTENT_MEMORY_QUERY_MISMATCH')
    now = float(clock())
    active = tuple(m for m in context.memory_metadata if m.timestamp <= now < m.timestamp+m.ttl)
    return _assemble(context.user_id, context.session_id, request.message, active, context.session_memory,
        degraded=context.degraded or len(active) != len(context.memory_metadata),
        errors=(*context.error_codes, *(('INTENT_MEMORY_EXPIRED',) if len(active) != len(context.memory_metadata) else ())))


def has_memory(context):
    return context is not None and (context.user_profile_memory is not None or context.session_memory is not None)


def feature_id(term, normalizer):
    """Exact existing ontology lookup, not NLP inference or copied regex."""
    for name, entry in normalizer.ontology.items():
        aliases = [name, entry.intent_term, entry.parser_term, *entry.aliases,
                   *entry.variants, *(a for items in entry.variants.values() for a in items)]
        if term.casefold() in {a.casefold() for a in aliases}: return name
    return None


class IntentMemoryAdapter:
    def __init__(self, reader, *, clock=time.time):
        self.reader, self.clock = reader, clock
        self.parser = QueryParser()

    def feature_id(self, term):
        return feature_id(term, self.parser.normalizer)

    async def build(self, request: NaturalLanguageRequest, principal: Principal, session_id=None):
        if (not isinstance(principal, Principal) or not isinstance(principal.user_id, str)
            or not principal.user_id.strip() or len(principal.user_id) > 64):
            raise IntentMemoryError('INTENT_MEMORY_IDENTITY_REQUIRED')
        if session_id is not None and (not isinstance(session_id, str) or not session_id.strip() or len(session_id) > 64):
            raise IntentMemoryError('INTENT_MEMORY_SESSION_INVALID')
        if not isinstance(request, NaturalLanguageRequest):
            raise IntentMemoryError('INTENT_MEMORY_REQUEST_INVALID')
        request = NaturalLanguageRequest.model_validate(request.model_dump())
        now, metas, errors, session = float(self.clock()), [], [], None
        try:
            profile = await self.reader.get_user_profile(principal.user_id)
            if profile is not None:
                if not isinstance(profile, tuple) or len(profile) > 64:
                    raise IntentMemoryError('INTENT_MEMORY_SCHEMA_INVALID')
                if any(not isinstance(raw, MemoryRecord) for raw in profile):
                    raise IntentMemoryError('INTENT_MEMORY_SCHEMA_INVALID')
                profile = tuple(MemoryRecord.model_validate(raw.model_dump()) for raw in profile)
                for record in profile:
                    if record.user_id != principal.user_id or record.scope != MemoryScope.USER_PROFILE:
                        raise IntentMemoryError('INTENT_MEMORY_OWNER_MISMATCH')
                # Stable latest-per-field selection. Behaviors/feedback/temporary needs are NOT preferences.
                used = set()
                for r in sorted(profile, key=lambda r: (-r.created_at, r.id)):
                    if (r.source != MemorySource.USER_EXPLICIT or not r.created_at <= now < r.expire_at
                        or not isinstance(r.value, TermsValue)): continue
                    field = {'preferred_categories': 'preferred_categories', 'preferred_brands': 'preferred_brands',
                             'positive_features': 'soft_preferences'}.get(r.key)
                    if field is None or field in used: continue
                    values = tuple(dict.fromkeys(self.feature_id(v) for v in r.value.terms)) if field == 'soft_preferences' else r.value.terms
                    if any(v is None for v in values):
                        errors.append('INTENT_MEMORY_UNSUPPORTED_FEATURE'); continue
                    used.add(field)
                    metas.append(IntentMemoryMetadata(record_id=r.id, scope='USER_PROFILE', field=field,
                        source='USER_EXPLICIT', values=values, timestamp=r.created_at,
                        ttl=r.expire_at-r.created_at, confidence=r.confidence))
        except (MemoryPayloadError, MemoryLayerError) as exc:
            errors.append(exc.code); metas = []
        except ValidationError:
            raise IntentMemoryError('INTENT_MEMORY_SCHEMA_INVALID') from None
        if session_id is not None:
            try:
                raw = await self.reader.get_session_context(principal.user_id, session_id)
                if raw is not None:
                    if not isinstance(raw, ConversationContext): raise IntentMemoryError('INTENT_MEMORY_SCHEMA_INVALID')
                    raw = ConversationContext.model_validate(raw.model_dump())
                    if raw.user_id != principal.user_id or raw.session_id != session_id:
                        raise IntentMemoryError('INTENT_MEMORY_OWNER_MISMATCH')
                    latest = sorted((r for r in raw.records if r.created_at <= now < r.expire_at),
                                    key=lambda r: (-r.created_at, r.id))
                    query_record = next((r for r in latest if r.key == 'need'), None)
                    candidates = next((r for r in latest if r.key == 'recommendation_summary'
                        and (query_record is None or r.created_at == query_record.created_at)), None)
                    session = SessionIntentMemory(previous_query=query_record.value.text if query_record else None,
                        previous_candidates=tuple(PreviousCandidate(product_id=p.product_id, category=p.category,
                            price=p.price) for p in candidates.value.products) if candidates else ())
                    for record, field in ((query_record, 'session_query'), (candidates, 'session_candidates')):
                        if record is None or field == 'session_candidates' and not record.value.products: continue
                        metas.append(IntentMemoryMetadata(record_id=record.id, scope='SESSION', field=field,
                            source=record.source.value, timestamp=record.created_at,
                            ttl=record.expire_at-record.created_at, confidence=record.confidence))
            except (MemoryPayloadError, MemoryLayerError) as exc:
                errors.append(exc.code); session = None
            except ValidationError:
                raise IntentMemoryError('INTENT_MEMORY_SCHEMA_INVALID') from None
        # Keep complete fields/records; never cut serialized JSON.
        while True:
            try:
                return _assemble(principal.user_id, session_id, request.message, metas, session,
                                 degraded=bool(errors), errors=errors)
            except ValidationError as exc:
                if any(e['msg'] == 'Value error, INTENT_MEMORY_CHARACTER_BUDGET'
                       for e in exc.errors(include_input=False, include_context=False)) and metas:
                    metas.pop(); errors.append('INTENT_MEMORY_TRIMMED')
                else: raise IntentMemoryError('INTENT_MEMORY_SCHEMA_INVALID') from None


def check_memory_proposal(proposal, request, context):
    """Reject ungrounded assertions. Does not convert, execute or change output."""
    if not has_memory(context): return
    parser = QueryParser()
    current = parser.parse(request.message)
    if current.needs_clarification:
        if proposal.task_type != 'clarification' or proposal.categories or any((
            proposal.hard_constraints.price_min is not None, proposal.hard_constraints.price_max is not None,
            proposal.hard_constraints.brands, proposal.hard_constraints.excluded_brands)):
            raise IntentMemoryError('INTENT_MEMORY_UNGROUNDED', 'CURRENT_QUERY_UNCONFIRMED')
        return
    canonical = IntentGuard().categories.mapping
    actual_categories = [canonical.get(c) for c in proposal.categories]
    hard = proposal.hard_constraints
    checks = [(set(actual_categories) == set(current.categories), 'categories'),
        (hard.price_min == current.price_min and hard.price_max == current.price_max, 'price'),
        ({b.casefold() for b in hard.brands} == {b.casefold() for b in current.brands}, 'brands'),
        ({b.casefold() for b in hard.excluded_brands} == {b.casefold() for b in current.excluded_brands}, 'excluded_brands')]
    for valid, field in checks:
        if not valid: raise IntentMemoryError('INTENT_MEMORY_CONSTRAINT_LEAKAGE', field.upper())
    allowed_soft = set(context.user_profile_memory.soft_preferences) if context.user_profile_memory else set()
    allowed_soft.update(feature_id(f, parser.normalizer) for f in current.positive_features)
    allowed_soft.discard(None)
    disallowed = {feature_id(f, parser.normalizer) for f in current.negative_features}
    if any(f not in allowed_soft or f in disallowed for f in proposal.soft_preferences):
        raise IntentMemoryError('INTENT_MEMORY_SOFT_UNGROUNDED')
    if proposal.negative_constraints:
        raise IntentMemoryError('INTENT_MEMORY_UNSUPPORTED_NEGATIVE')
    if set(proposal.occasion) != ({current.occasion} if current.occasion else set()):
        raise IntentMemoryError('INTENT_MEMORY_UNGROUNDED_OCCASION')


@dataclass(frozen=True)
class MemoryIntentAdmission:
    success: bool
    result: IntentGuardResult | None = None
    error_code: str | None = None
    cause_code: str | None = None
    stage: str = 'QUERY'

    @property
    def validated_intent(self): return self.result.validated_intent if self.success else None

    @property
    def metadata(self): return self.result.metadata if self.success else None


class MemoryAwareIntentGuard:
    """Explicit opt-in wrapper. Original IntentGuard remains unchanged."""
    def validate(self, proposal, request, context=None, *, case_id='isolated', clock=time.time):
        try:
            proposal = LLMIntentProposal.model_validate(proposal.model_dump() if isinstance(proposal, LLMIntentProposal) else proposal)
            if context is not None:
                context = prepare_intent_context(context, request, clock=clock)
                check_memory_proposal(proposal, request, context)
        except IntentMemoryError as exc:
            return MemoryIntentAdmission(False, error_code=exc.code, cause_code=exc.cause_code)
        except ValidationError:
            return MemoryIntentAdmission(False, error_code='INTENT_MEMORY_PROPOSAL_INVALID')
        result = IntentGuard().validate(proposal, request, case_id=case_id)
        return MemoryIntentAdmission(result.success, result=result, error_code=result.error_code,
            cause_code=result.violations[0].code if result.violations else None)
