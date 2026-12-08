"""Strict context/projection tests: fake Reader only, no actual storage."""
import asyncio
import time
from unittest.mock import patch
import pytest
from pydantic import ValidationError

from models.intent_context import (IntentContext, ProfileIntentMemory, IntentMemoryMetadata,
    SessionIntentMemory, PreviousCandidate, IntentMemoryError)
from models.query_intent_schema import NaturalLanguageRequest
from memory.models import (MemoryRecord, MemoryScope, MemorySource, TermsValue, BehaviorValue,
    ConversationContext, TextValue, RecommendationValue, RecommendedProduct)
from services.authentication import Principal
from services.intent_memory_adapter import IntentMemoryAdapter, prepare_intent_context

NOW = time.time()


def request(text='推荐一个电脑'): return NaturalLanguageRequest(message=text)


def principal(user='U001'): return Principal(user_id=user, roles=frozenset({'user'}))


def context(query='推荐一个电脑', *, terms=('battery',), brands=(), timestamp=NOW-10, ttl=3600.0):
    metadata = []
    for field, values in [('soft_preferences', terms), ('preferred_brands', brands)]:
        if values:
            metadata.append(IntentMemoryMetadata(record_id=field, scope='USER_PROFILE', field=field,
                values=values, source='USER_EXPLICIT', timestamp=timestamp, ttl=ttl, confidence=0.9))
    return IntentContext(user_id='U001', current_query=query,
        user_profile_memory=ProfileIntentMemory(soft_preferences=terms, preferred_brands=brands),
        memory_metadata=tuple(metadata))


def record(key='positive_features', terms=('续航',), *, user='U001', scope=MemoryScope.USER_PROFILE,
           session=None, source=MemorySource.USER_EXPLICIT, value=None, created=NOW-10, ident='fact'):
    return MemoryRecord(id=ident, user_id=user, scope=scope, session_id=session, key=key,
        value=value or TermsValue(terms=terms), source=source, confidence=0.7,
        created_at=created, expire_at=created+3600.0)


class Reader:
    def __init__(self, profile=None, session=None): self.profile, self.session, self.calls = profile, session, []
    async def get_user_profile(self, user): self.calls.append(('profile', user)); return self.profile
    async def get_session_context(self, user, session): self.calls.append(('session', user, session)); return self.session
    async def get_task_context(self, *args): raise AssertionError('Task Memory prohibited')


def test_users_and_sessions_are_scoped_before_reads():
    reader = Reader()
    adapter = IntentMemoryAdapter(reader, clock=lambda: NOW)
    for user, session in [('U001', 'A'), ('U001', 'B'), ('U002', 'A')]:
        value = asyncio.run(adapter.build(request(), principal(user), session))
        assert value.user_id == user and value.session_id == session
        assert value.user_profile_memory is None and value.session_memory is None
    assert reader.calls == [('profile','U001'), ('session','U001','A'),
        ('profile','U001'), ('session','U001','B'), ('profile','U002'), ('session','U002','A')]


@pytest.mark.parametrize('session', ['', ' ', 'x'*65, 3])
def test_bad_identity_rejected_before_read(session):
    reader = Reader()
    with pytest.raises(IntentMemoryError):
        asyncio.run(IntentMemoryAdapter(reader).build(request(), principal(), session))
    assert not reader.calls


def test_known_read_error_is_observable_unknown_error_propagates():
    from memory.models import MemoryLayerError
    class Broken(Reader):
        async def get_user_profile(self, user): raise self.error
    reader = Broken()
    reader.error = MemoryLayerError('MEMORY_READ_UNAVAILABLE')
    value = asyncio.run(IntentMemoryAdapter(reader).build(request(), principal()))
    assert value.degraded and value.error_codes == ('MEMORY_READ_UNAVAILABLE',)
    assert value.user_profile_memory is None
    reader.error = RuntimeError('internal diagnostic')
    with pytest.raises(RuntimeError): asyncio.run(IntentMemoryAdapter(reader).build(request(), principal()))


def test_existing_sqlite_reader_read_only_projection(tmp_path):
    import json
    import sqlite3
    import hashlib
    from memory.adapters.existing_memory_adapter import ExistingMemoryReader
    from services.memory_store import DDL
    path = tmp_path/'only-test.sqlite'
    with sqlite3.connect(path) as conn:
        for sql in DDL: conn.execute(sql)
        payload = dict(event_id='event-1', user_id='U001', event_type='preference',
            categories=['笔记本'], occurred_at=NOW-10)
        # Existing store codec accepts versionless legacy payloads.
        conn.execute('INSERT INTO memory_events(event_id,user_id,kind,payload,occurred) VALUES(?,?,?,?,?)',
            ('event-1','U001','preference',json.dumps(payload),NOW-10))
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    adapter = IntentMemoryAdapter(ExistingMemoryReader(path, clock=lambda:NOW), clock=lambda:NOW)
    first = asyncio.run(adapter.build(request(), principal()))
    other = asyncio.run(adapter.build(request(), principal('U002')))
    assert first.user_profile_memory.preferred_categories == ('笔记本',)
    assert first.user_profile_memory.soft_preferences == ()
    assert other.user_profile_memory is None
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


@pytest.mark.parametrize('change', [{'task_memory': {}}, {'user_id': ''}, {'current_query': ''},
    {'memory_metadata': ()}, {'user_profile_memory': {'price_max': 5000}},
    {'user_profile_memory': ProfileIntentMemory(soft_preferences=('gaming',))}])
def test_context_schema_and_provenance(change):
    with pytest.raises(ValidationError): IntentContext.model_validate(context().model_dump() | change)


@pytest.mark.parametrize('change', [{'source': 'SYSTEM_AUTO'}, {'scope': 'TASK'},
    {'confidence': 2.0}, {'ttl': -1.0}, {'ttl': float('inf')}, {'source': 'SYSTEM_OBSERVED'}])
def test_metadata_strict(change):
    raw = context().memory_metadata[0].model_dump() | change
    with pytest.raises(ValidationError): IntentMemoryMetadata.model_validate(raw)


def test_adapter_maps_only_explicit_stable_features():
    reader = Reader((record(),))
    value = asyncio.run(IntentMemoryAdapter(reader, clock=lambda: NOW).build(request(), principal()))
    assert value.user_profile_memory.soft_preferences == ('battery',)
    meta = value.memory_metadata[0]
    assert meta.confidence == 0.7 and meta.timestamp == NOW-10 and meta.ttl == 3600.0
    assert reader.calls == [('profile', 'U001')]


def test_click_purchase_not_inferred_preferences():
    behavior = record('recent_behavior', source=MemorySource.SYSTEM_OBSERVED,
        value=BehaviorValue(event_type='click', product_id='Mac', occurred_at=NOW-10))
    value = asyncio.run(IntentMemoryAdapter(Reader((behavior,)), clock=lambda: NOW).build(request(), principal()))
    assert value.user_profile_memory is None and not value.memory_metadata


def test_foreign_user_or_temporary_profile_rejected():
    for item in (record(user='U002'), record(scope=MemoryScope.SESSION, session='S')):
        with pytest.raises(IntentMemoryError):
            asyncio.run(IntentMemoryAdapter(Reader((item,)), clock=lambda: NOW).build(request(), principal()))


def test_session_projection_does_not_invent_previous_intent():
    need = record('need', scope=MemoryScope.SESSION, session='S', value=TextValue(text='5000元手机'), ident='query')
    rec = record('recommendation_summary', scope=MemoryScope.SESSION, session='S',
        source=MemorySource.SYSTEM_OBSERVED, ident='products', value=RecommendationValue(products=(
            RecommendedProduct(product_id='P1', category='手机', price=3999.0),)))
    session = ConversationContext(user_id='U001', session_id='S', records=(need, rec))
    value = asyncio.run(IntentMemoryAdapter(Reader(session=session), clock=lambda: NOW).build(request('第二个怎么样'), principal(), 'S'))
    assert value.session_memory.previous_query == '5000元手机'
    assert value.session_memory.previous_intent_summary is None
    assert value.session_memory.previous_candidates[0].product_id == 'P1'
    assert 'task' not in value.model_dump_json()


def test_expired_metadata_removes_values_without_refreshing_ttl():
    raw = context(timestamp=NOW-4000)
    value = prepare_intent_context(raw, request(), clock=lambda: NOW)
    assert value.user_profile_memory is None and not value.memory_metadata
    assert value.degraded and 'INTENT_MEMORY_EXPIRED' in value.error_codes
    assert raw.user_profile_memory.soft_preferences == ('battery',)


def test_context_query_mismatch_and_unknown_fields_rejected():
    with pytest.raises(IntentMemoryError, match='QUERY_MISMATCH'):
        prepare_intent_context(context(), request('手机'))


def test_frozen_model_and_full_current_query():
    query = '需求'*995+'预算5000手机'
    value = context(query)
    assert prepare_intent_context(value, request(query)).current_query == query
    with pytest.raises(ValidationError): value.current_query = 'changed'


def test_session_mismatched_owner_rejected():
    session = ConversationContext(user_id='U002', session_id='S')
    with pytest.raises(IntentMemoryError, match='OWNER_MISMATCH'):
        asyncio.run(IntentMemoryAdapter(Reader(session=session)).build(request(), principal(), 'S'))
