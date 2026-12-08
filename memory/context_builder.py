"""Opt-in composition only. No Parser, Planner, Prompt or runtime invocation."""
import json
import time

from pydantic import Field, TypeAdapter, ValidationError

from models.query_intent_schema import NaturalLanguageRequest, ValidatedUserIntent, ClarificationResult
from services.authentication import Principal
from services.memory_validation import MemoryPayloadError
from .context import AgentContext
from .memory_reader import MemoryReader
from .models import (Contract, Identifier, MemoryRecord, MemoryScope, ConversationContext,
                     TaskContext, MemoryLayerError)


class ContextPolicy(Contract):
    max_records: int = Field(default=32, ge=1, le=64)
    max_memory_chars: int = Field(default=2000, ge=256, le=8000)


def _group(key):
    return {'preferred_categories': 'category', 'avoid_category': 'category',
        'preferred_brands': 'brand', 'avoid_brand': 'brand', 'favorite_brand': 'brand',
        'positive_features': 'feature', 'negative_features': 'feature',
        'price_range': 'budget', 'need': 'need', 'favorite_product': 'product'}.get(key)


class ContextBuilder:
    def __init__(self, reader: MemoryReader | None = None, *, policy: ContextPolicy | None = None,
                 clock=time.time):
        self.reader, self.clock = reader, clock
        self.policy = ContextPolicy.model_validate((policy or ContextPolicy()).model_dump())

    async def build(self, request: NaturalLanguageRequest, principal: Principal, session_id=None, *,
                    current_intent: ValidatedUserIntent | None = None, task_id=None) -> AgentContext:
        try:
            if not isinstance(principal, Principal): raise ValueError('NO_PRINCIPAL')
            user_id = TypeAdapter(Identifier).validate_python(principal.user_id, strict=True)
            # A dict or subclass with a forged user_id fails extra=forbid.
            request = NaturalLanguageRequest.model_validate(
                request.model_dump() if isinstance(request, NaturalLanguageRequest) else request)
            for value in (session_id, task_id):
                if value is not None: TypeAdapter(Identifier).validate_python(value, strict=True)
            if task_id is not None and session_id is None: raise ValueError('TASK_REQUIRES_SESSION')
            if current_intent is not None:
                if type(current_intent) not in (ValidatedUserIntent, ClarificationResult):
                    raise ValueError('INVALID_INTENT_TYPE')
                current_intent = type(current_intent).model_validate(current_intent.model_dump()).model_copy(deep=True)
                if current_intent.raw_query != request.message: raise ValueError('INTENT_QUERY_MISMATCH')
        except (ValidationError, ValueError) as exc:
            raise MemoryLayerError('CONTEXT_INPUT_INVALID') from None
        now, errors, degraded = float(self.clock()), [], False

        async def read(method, *args):
            nonlocal degraded
            if self.reader is None: return None
            try:
                raw = await getattr(self.reader, method)(*args)
                if raw is None: return None
                if method == 'get_user_profile':
                    records = TypeAdapter(tuple[MemoryRecord, ...]).validate_python(raw, strict=True)
                    if len(records) > 64: raise MemoryLayerError('MEMORY_SCHEMA_ERROR')
                    if any(r.user_id != user_id or r.scope != MemoryScope.USER_PROFILE for r in records):
                        raise MemoryLayerError('MEMORY_OWNER_MISMATCH')
                    return records
                model = ConversationContext if method == 'get_session_context' else TaskContext
                if not isinstance(raw, model): raise MemoryLayerError('MEMORY_SCHEMA_ERROR')
                part = model.model_validate(raw.model_dump())
                if part.user_id != user_id or part.session_id != session_id:
                    raise MemoryLayerError('MEMORY_OWNER_MISMATCH')
                if method == 'get_task_context' and part.task_id != task_id:
                    raise MemoryLayerError('MEMORY_OWNER_MISMATCH')
                return part
            except MemoryPayloadError as exc:
                degraded = True; errors.append(exc.code); return None
            except MemoryLayerError as exc:
                degraded = True; errors.append(exc.code); return None
            except ValidationError:
                degraded = True; errors.append('MEMORY_SCHEMA_ERROR'); return None
            except (OSError, TimeoutError):
                degraded = True; errors.append('MEMORY_READ_UNAVAILABLE'); return None
            # Unknown program failures are intentionally not suppressed.

        profile = await read('get_user_profile', user_id)
        conversation = await read('get_session_context', user_id, session_id) if session_id is not None else None
        task = await read('get_task_context', user_id, task_id) if task_id is not None else None
        if task is not None and not task.created_at <= now < task.expire_at: task = None
        records = [*(profile or ()), *(conversation.records if conversation else ()),
                   *(task.constraints if task else ())]
        active = [r for r in records if r.created_at <= now < r.expire_at]
        omitted = len(records)-len(active)
        # Current fields are authoritative. Do NOT parse the query or infer
        # constraints when Intent is absent. History stays separately labeled;
        # it does not become an effective Intent or executable hard constraint.
        # need is historical text, never an executable constraint. Keep it
        # available to future explicitly authorized readers without parsing it.
        used = set()
        if current_intent is None:
            if any(_group(r.key) for r in active) or task is not None and task.intent_summary:
                degraded = True; errors.append('MEMORY_PRIORITY_UNRESOLVED')
        else:
            if current_intent.categories: used.add('category')
            if current_intent.brands or current_intent.excluded_brands: used.add('brand')
            if current_intent.positive_features or current_intent.negative_features: used.add('feature')
            if current_intent.price_min is not None or current_intent.price_max is not None: used.add('budget')
        priority = {MemoryScope.TASK: 0, MemoryScope.SESSION: 1, MemoryScope.USER_PROFILE: 2}
        selected, seen = [], set()
        for record in sorted(active, key=lambda r: (priority[r.scope],
                r.key == 'recommendation_summary', -r.created_at, r.id)):
            group = _group(record.key)
            fingerprint = (record.scope, record.key, record.source, record.value.model_dump_json())
            if fingerprint in seen or group is not None and group in used:
                omitted += 1; continue
            seen.add(fingerprint)
            if group: used.add(group)
            selected.append(record)
        def pack():
            p = tuple(r for r in selected if r.scope == MemoryScope.USER_PROFILE) or None
            s = tuple(r for r in selected if r.scope == MemoryScope.SESSION)
            t = tuple(r for r in selected if r.scope == MemoryScope.TASK)
            conv = ConversationContext(user_id=user_id, session_id=session_id, records=s) if s else None
            task_value = task.model_copy(update={'constraints': t}) if task is not None else None
            # Bound full serialized memory projections, not slices of JSON.
            encoded = json.dumps({'user_profile': [r.model_dump(mode='json') for r in p] if p else None,
                'conversation_context': conv.model_dump(mode='json') if conv else None,
                'task_context': task_value.model_dump(mode='json') if task_value else None},
                ensure_ascii=False, separators=(',', ':'))
            return p, conv, task_value, len(encoded)
        trimmed = False
        while len(selected) > self.policy.max_records or pack()[3] > self.policy.max_memory_chars:
            trimmed = True
            if (len(selected) <= self.policy.max_records and task is not None
                and task.intent_summary is not None and not any(r.scope != MemoryScope.TASK for r in selected)):
                task = task.model_copy(update={'intent_summary': None})
                errors.append('MEMORY_TASK_SUMMARY_OMITTED')
            elif selected: selected.pop(); omitted += 1
            elif task is not None: task = None
            else: break
        if trimmed:
            degraded = True; errors.append('MEMORY_CONTEXT_TRIMMED')
        p, conv, task_value, chars = pack()
        return AgentContext(user_id=user_id, session_id=session_id, current_query=request.message,
            current_intent=current_intent, conversation_context=conv, user_profile=p,
            task_context=task_value, degraded=degraded, error_codes=tuple(dict.fromkeys(errors)),
            omitted_records=omitted, memory_chars=chars)
