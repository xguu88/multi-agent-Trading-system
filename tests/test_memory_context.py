"""Isolated Step10: fake readers/evidence, temporary SQLite, no Runtime calls."""
import asyncio
from contextlib import closing
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace
import uuid
from unittest.mock import patch

import pytest
from pydantic import ValidationError
from sqlalchemy.engine import make_url

from memory.models import (MemoryRecord, MemoryScope as Scope, MemorySource as Source,
    TermsValue, BudgetValue, TextValue, BehaviorValue, ConversationContext, TaskContext, MemoryLayerError)
from memory.context import AgentContext
from memory.context_builder import ContextBuilder, ContextPolicy
from memory.adapters.existing_memory_adapter import ExistingMemoryReader, ExistingMemoryReadPolicy
from memory.memory_proposal import MemoryUpdateProposal, MemoryWriteEvidence, MemoryExtractor
from memory.memory_guard import MemoryGuard
from models.query_intent_schema import NaturalLanguageRequest, ValidatedUserIntent
from services.authentication import Principal
from services.memory_store import DDL


NOW = 1000000.0


def run(awaitable): return asyncio.run(awaitable)


def principal(user='U001'):
    return Principal(user_id=user, roles=frozenset({'user'}))


def intent(query='推荐手机', **changes):
    return ValidatedUserIntent(raw_query=query, effective_query=query, categories=['手机'],
        confidence=1.0, source='RULE', **changes)


def record(user='U001', key='preferred_brands', value=None, scope=Scope.USER_PROFILE,
           session=None, task=None, ident='fact', created=NOW-10, expires=NOW+100, source=Source.USER_EXPLICIT):
    return MemoryRecord(id=ident, user_id=user, scope=scope, session_id=session, task_id=task,
        key=key, value=value or TermsValue(terms=('小米',)), source=source,
        confidence=1.0, created_at=created, expire_at=expires)


class FakeReader:
    def __init__(self, profile=None, session=None, task=None, error=None):
        self.profile, self.session, self.task, self.error = profile, session, task, error
        self.calls = []

    async def _read(self, name, args, result):
        self.calls.append((name, *args))
        if self.error is not None: raise self.error
        return result

    async def get_user_profile(self, user): return await self._read('profile', (user,), self.profile)
    async def get_session_context(self, user, session): return await self._read('session', (user, session), self.session)
    async def get_task_context(self, user, task): return await self._read('task', (user, task), self.task)


def build(reader=None, *, query='推荐手机', current=None, session=None, task=None, policy=None, user='U001'):
    return run(ContextBuilder(reader, policy=policy, clock=lambda: NOW).build(
        NaturalLanguageRequest(message=query), principal(user), session,
        current_intent=current, task_id=task))


def flatten(ctx):
    return (*(ctx.user_profile or ()), *(ctx.conversation_context.records if ctx.conversation_context else ()),
            *(ctx.task_context.constraints if ctx.task_context else ()))


@pytest.mark.parametrize('changes', [{'confidence': '1'}, {'confidence': 2.0},
    {'source': 'SYSTEM_AUTO'}, {'value': {'arbitrary': 'dict'}}, {'user_id': '  '},
    {'expire_at': NOW-20}, {'secret': 'forbidden'}, {'scope': Scope.SESSION}])
def test_record_strict_schema(changes):
    with pytest.raises(ValidationError): MemoryRecord.model_validate(record().model_dump() | changes)


def test_record_frozen_and_nested_values_typed():
    value = record()
    with pytest.raises(ValidationError): value.confidence = 0.2
    assert isinstance(value.value.terms, tuple)
    with pytest.raises(ValidationError): record(key='price_range', value=TermsValue(terms=('5000',)))


def test_user_isolation_wrong_reader_owner_is_dropped():
    output = build(FakeReader(profile=(record(user='U002'),)), current=intent())
    assert output.user_profile is None and output.degraded
    assert 'MEMORY_OWNER_MISMATCH' in output.error_codes


def test_principal_is_only_identity_source():
    reader = FakeReader(profile=(record(),))
    output = build(reader, current=intent())
    assert output.user_id == 'U001' and reader.calls == [('profile', 'U001')]


def test_forged_request_user_rejected_before_read():
    reader = FakeReader()
    with pytest.raises(MemoryLayerError, match='CONTEXT_INPUT_INVALID'):
        run(ContextBuilder(reader).build({'message': '手机', 'user_id': 'U002'}, principal()))
    assert not reader.calls


def test_missing_principal_and_task_without_session_rejected():
    with pytest.raises(MemoryLayerError):
        run(ContextBuilder().build(NaturalLanguageRequest(message='手机'), None))
    with pytest.raises(MemoryLayerError): build(task='T')


def test_current_budget_overrides_history_preserves_query_and_intent():
    query = '推荐10000以内手机'
    value = intent(query, price_max=10000.0)
    before = deepcopy(value.model_dump())
    old = record(key='price_range', value=BudgetValue(maximum=5000.0))
    output = build(FakeReader(profile=(old,)), query=query, current=value)
    assert output.current_query == query and output.current_intent.model_dump() == before
    assert not flatten(output) and value.model_dump() == before
    output.current_intent.categories.append('测试')
    assert value.model_dump() == before


def test_full_2000_char_query_not_truncated():
    query = '说明'*995 + '预算10000手机'
    assert len(query) <= 2000
    value = intent(query, price_max=10000.0)
    output = build(query=query, current=value)
    assert output.current_query == query and output.current_intent.price_max == 10000


def test_intent_query_mismatch_rejected():
    with pytest.raises(MemoryLayerError): build(query='手机', current=intent('电脑'))


def test_expiry_and_future_facts_filtered():
    past = record(ident='past', created=NOW-20, expires=NOW)
    future = record(ident='future', created=NOW+1, expires=NOW+100)
    output = build(FakeReader(profile=(past, future)), current=intent())
    assert output.user_profile is None and output.omitted_records == 2


def test_no_intent_does_not_guess_constraints():
    behavior = record(ident='view', key='recent_behavior', value=BehaviorValue(
        event_type='click', product_id='Mac', occurred_at=NOW-10), source=Source.SYSTEM_OBSERVED)
    output = build(FakeReader(profile=(record(), behavior)))
    assert output.current_intent is None
    assert {r.key for r in flatten(output)} == {'preferred_brands', 'recent_behavior'}
    assert output.degraded and 'MEMORY_PRIORITY_UNRESOLVED' in output.error_codes


def test_task_session_profile_priority_and_task_interface_restore():
    p = record(ident='profile', key='price_range', value=BudgetValue(maximum=5000.0))
    s = record(ident='session', key='price_range', value=BudgetValue(maximum=6000.0),
               scope=Scope.SESSION, session='S')
    t = record(ident='task', key='price_range', value=BudgetValue(maximum=7000.0),
               scope=Scope.TASK, session='S', task='T')
    session = ConversationContext(user_id='U001', session_id='S', records=(s,))
    task = TaskContext(user_id='U001', session_id='S', task_id='T', intent_summary='旧的预算需求',
        constraints=(t,), status='WAITING', pending_action='WAIT_FOR_CLARIFICATION',
        created_at=NOW-10, expire_at=NOW+100)
    reader = FakeReader((p,), session, task)
    output = build(reader, current=intent(), session='S', task='T')
    assert [r.id for r in flatten(output)] == ['task']
    assert output.task_context.pending_action == 'WAIT_FOR_CLARIFICATION'
    assert output.task_context.intent_summary == task.intent_summary == '旧的预算需求'
    assert reader.calls[-1] == ('task', 'U001', 'T')


@pytest.mark.parametrize('wrong', ['user', 'session', 'task'])
def test_task_ownership_checked(wrong):
    task = TaskContext(user_id='U002' if wrong == 'user' else 'U001',
        session_id='OTHER' if wrong == 'session' else 'S', task_id='OTHER' if wrong == 'task' else 'T',
        created_at=NOW-10, expire_at=NOW+100)
    output = build(FakeReader(task=task), current=intent(), session='S', task='T')
    assert output.task_context is None and output.degraded


def test_no_session_does_not_read_any_conversation_or_task():
    reader = FakeReader()
    build(reader)
    assert reader.calls == [('profile', 'U001')]


def test_duplicate_records_merge_without_extending_ttl():
    a, b = record(ident='a'), record(ident='b', created=NOW-5, expires=NOW+50)
    output = build(FakeReader((a, b)), current=intent())
    assert len(output.user_profile) == 1 and output.user_profile[0].id == 'b'
    assert output.user_profile[0].expire_at == NOW+50


def test_structured_budget_removes_whole_records_and_json_parses():
    records = tuple(record(ident=str(i), key='recent_behavior', value=BehaviorValue(
        event_type='view', product_id='商品'+str(i), occurred_at=NOW-10), source=Source.SYSTEM_OBSERVED)
        for i in range(20))
    output = build(FakeReader(records), current=intent(), policy=ContextPolicy(max_records=2, max_memory_chars=700))
    assert len(flatten(output)) <= 2 and output.memory_chars <= 700
    assert output.degraded and 'MEMORY_CONTEXT_TRIMMED' in output.error_codes
    assert json.loads(output.model_dump_json())['current_query'] == '推荐手机'


def test_unknown_reader_program_error_propagates_without_empty_success():
    with pytest.raises(RuntimeError, match='program bug'):
        build(FakeReader(error=RuntimeError('program bug')))


def test_invalid_reader_structure_degrades():
    output = build(FakeReader(profile=['bad']), current=intent())
    assert output.degraded and output.user_profile is None


def proposal_and_evidence(*, scope=Scope.TASK, source=Source.USER_EXPLICIT, key='preferred_brands',
                          value=None, durable=False):
    value = value or TermsValue(terms=('Mac',))
    common = dict(user_id='U001', source=source, key=key, value=value, evidence_id='ev')
    ids = {'session_id': 'S', 'task_id': 'T'} if scope == Scope.TASK else {'session_id': 'S'} if scope == Scope.SESSION else {}
    evidence = MemoryWriteEvidence(**common, **ids, max_scope=scope, explicit_durable=durable, observed_at=NOW)
    proposal = MemoryUpdateProposal(**common, **ids, scope=scope, confidence=1.0, reason='用户明确表达')
    return proposal, evidence


def test_extractor_and_guard_are_pure_no_writer_called():
    proposal, evidence = proposal_and_evidence()
    assert MemoryExtractor().extract(evidence).value == proposal.value
    result = MemoryGuard().validate(proposal, evidence, principal(), expire_at=NOW+60)
    assert result.success and result.approved_record.scope == Scope.TASK


def test_this_time_mac_cannot_become_long_term_preference():
    proposal, evidence = proposal_and_evidence()
    forged = proposal.model_copy(update={'scope': Scope.USER_PROFILE})
    assert MemoryGuard().validate(forged, evidence, principal(), expire_at=NOW+100).error_code == 'MEMORY_SCOPE_ESCALATION'
    proposal, evidence = proposal_and_evidence(scope=Scope.USER_PROFILE)
    assert MemoryGuard().validate(proposal, evidence, principal(), expire_at=NOW+100).error_code == 'MEMORY_DURABILITY_UNPROVEN'


def test_ongoing_explicit_preference_is_reviewable_not_auto_saved():
    proposal, evidence = proposal_and_evidence(scope=Scope.USER_PROFILE, durable=True, key='avoid_category',
                                             value=TermsValue(terms=('gaming_laptop',)))
    assert MemoryGuard().validate(proposal, evidence, principal(), expire_at=NOW+100).success


@pytest.mark.parametrize('key', ['favorite_brand', 'favorite_product', 'risk_preference'])
def test_automatic_high_risk_preferences_rejected(key):
    proposal, evidence = proposal_and_evidence(source=Source.SYSTEM_OBSERVED, key=key)
    result = MemoryGuard().validate(proposal, evidence, principal(), expire_at=NOW+100)
    assert not result.success and result.approved_record is None


def test_click_cannot_be_relabelled_as_favorite_brand():
    observed = BehaviorValue(event_type='click', product_id='Mac', occurred_at=NOW)
    proposal, evidence = proposal_and_evidence(source=Source.SYSTEM_OBSERVED, key='recent_behavior', value=observed)
    assert MemoryGuard().validate(proposal, evidence, principal(), expire_at=NOW+100).success
    changed = proposal.model_copy(update={'key': 'favorite_brand', 'value': TermsValue(terms=('Apple',)),
                                         'source': Source.USER_EXPLICIT})
    assert MemoryGuard().validate(changed, evidence, principal(), expire_at=NOW+100).error_code == 'MEMORY_SOURCE_MISMATCH'


@pytest.mark.parametrize('changes', [{'source': 'SYSTEM_AUTO'}, {'confidence': 5.0}, {'reason': ' '},
    {'user_id': 'U002'}, {'value': {'bad': 'dict'}}, {'evidence_id': 'foreign'}])
def test_bad_proposal_rejected(changes):
    proposal, evidence = proposal_and_evidence()
    raw = proposal.model_dump() | changes
    assert not MemoryGuard().validate(raw, evidence, principal(), expire_at=NOW+100).success


@pytest.fixture
def memory_db():
    path = Path(__file__).resolve().parents[1]/'.test_runs'/('step10-'+uuid.uuid4().hex)/'memory.sqlite'
    path.parent.mkdir(parents=True)
    with closing(sqlite3.connect(path)) as conn, conn:
        for statement in DDL[:7]: conn.execute(statement)
        conn.execute('CREATE TABLE orders(order_id TEXT PRIMARY KEY,user_id TEXT,product_id TEXT,status TEXT,created_time TEXT)')
    yield path
    path.unlink(missing_ok=True)
    path.parent.rmdir()


def insert_event(path, user='U001', event='preference', product=None, ident='ev', timestamp=NOW-10, payload=None):
    payload = payload if payload is not None else dict(user_id=user, event_id=ident, event_type=event,
        product_id=product, categories=['摄影'] if event == 'preference' else [])
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute('INSERT INTO memory_events VALUES(?,?,?,?,?)',
            (ident, user, event, json.dumps(payload, ensure_ascii=False) if not isinstance(payload, str) else payload, timestamp))


def reader(path, **kwargs): return ExistingMemoryReader(path, clock=lambda: NOW, **kwargs)


def test_sqlite_reader_reuses_existing_schema_without_writes(memory_db):
    insert_event(memory_db)
    before = hashlib.sha256(memory_db.read_bytes()).hexdigest()
    with patch('services.memory_store.MemoryStore.features', side_effect=AssertionError('side effect')):
        profile = run(reader(memory_db).get_user_profile('U001'))
    assert profile[0].value.terms == ('摄影',) and profile[0].source == Source.USER_EXPLICIT
    assert profile[0].confidence == 0.0  # legacy confidence unavailable, not inferred
    assert profile[0].expire_at == NOW-10+30*86400
    assert hashlib.sha256(memory_db.read_bytes()).hexdigest() == before
    with reader(memory_db)._connection() as conn:
        with pytest.raises(sqlite3.OperationalError): conn.execute('DELETE FROM memory_events')


def test_sqlite_owners_and_sessions_do_not_mix(memory_db):
    insert_event(memory_db)
    insert_event(memory_db, user='U002', ident='other')
    with closing(sqlite3.connect(memory_db)) as conn, conn:
        for u, s in [('U001', 'S'), ('U001', 'OTHER'), ('U002', 'S')]:
            conn.execute('INSERT INTO session_turns(user_id,session_id,payload,created) VALUES(?,?,?,?)',
                (u, s, json.dumps({'need': u+s, 'recommendations': []}), NOW-10))
    a, b = run(reader(memory_db).get_user_profile('U001')), run(reader(memory_db).get_user_profile('U002'))
    assert all(r.user_id == 'U001' for r in a) and all(r.user_id == 'U002' for r in b)
    session = run(reader(memory_db).get_session_context('U001', 'S'))
    assert session.records[0].value.text == 'U001S'
    assert all(r.session_id == 'S' and r.user_id == 'U001' for r in session.records)


def test_sqlite_valid_legacy_turn_and_existing_factory(memory_db):
    with closing(sqlite3.connect(memory_db)) as conn, conn:
        conn.execute('INSERT INTO session_turns(user_id,session_id,payload,created) VALUES(?,?,?,?)',
            ('U001', 'S', json.dumps({'need': '预算5000手机'}), NOW-10))
    old = SimpleNamespace(engine=SimpleNamespace(url=make_url('sqlite+aiosqlite:///'+memory_db.as_posix())),
        settings=SimpleNamespace(memory_retention_days=30, session_ttl_seconds=86400, session_history_limit=5), clock=lambda: NOW)
    adapted = ExistingMemoryReader.from_existing(SimpleNamespace(store=old))
    assert run(adapted.get_session_context('U001', 'S')).records[0].value.text == '预算5000手机'
    assert run(adapted.get_task_context('U001', 'T')) is None


def test_sqlite_expiry_cutoffs_and_no_reappearance(memory_db):
    insert_event(memory_db, timestamp=NOW-31*86400)
    assert run(reader(memory_db).get_user_profile('U001')) is None
    insert_event(memory_db, ident='fresh', timestamp=NOW-5)
    with closing(sqlite3.connect(memory_db)) as conn, conn:
        conn.execute('INSERT INTO memory_cutoffs VALUES(?,?)', ('U001', NOW-1))
    assert run(reader(memory_db).get_user_profile('U001')) is None
    insert_event(memory_db, ident='new', timestamp=NOW)
    assert len(run(reader(memory_db).get_user_profile('U001'))) == 1


@pytest.mark.parametrize('payload', ['{', '[]', {'categories': 'wrong'}, {'schema_version': 2},
    {'user_id': 'U002', 'event_type': 'preference', 'categories': ['摄影']}])
def test_sqlite_bad_payload_cold_start_with_machine_code(memory_db, payload):
    insert_event(memory_db, payload=payload)
    output = build(reader(memory_db), query='当前预算10000手机', current=intent('当前预算10000手机', price_max=10000.0))
    assert output.degraded and output.user_profile is None and output.error_codes
    assert output.current_intent.price_max == 10000


def test_sqlite_many_clicks_do_not_displace_preference(memory_db):
    insert_event(memory_db, timestamp=NOW-100)
    with closing(sqlite3.connect(memory_db)) as conn, conn:
        conn.executemany('INSERT INTO memory_events VALUES(?,?,?,?,?)', [(str(i), 'U001', 'click',
            json.dumps({'event_id': str(i), 'event_type': 'click', 'product_id': 'P'+str(i)}), NOW-50) for i in range(1100)])
    rows = run(reader(memory_db).get_user_profile('U001'))
    assert next(r for r in rows if r.key == 'preferred_categories').value.terms == ('摄影',)
    assert len(rows) <= 21


def test_missing_db_not_created_and_read_error_degrades(memory_db):
    missing = memory_db.parent/'missing.sqlite'
    with pytest.raises(MemoryLayerError, match='MEMORY_DATABASE_MISSING'): reader(missing)
    assert not missing.exists()
    with closing(sqlite3.connect(memory_db)) as conn, conn: conn.execute('DROP TABLE memory_events')
    output = build(reader(memory_db), current=intent())
    assert output.degraded and output.user_profile is None


def test_reader_schema_error_never_logs_sensitive_payload(memory_db, capsys):
    insert_event(memory_db, payload={'categories': 'SENSITIVE_MEMORY_SENTINEL'})
    output = build(reader(memory_db), current=intent())
    assert 'SENSITIVE_MEMORY_SENTINEL' not in output.model_dump_json()
    logs = capsys.readouterr()
    assert 'SENSITIVE_MEMORY_SENTINEL' not in logs.out+logs.err


def digest(text): return hashlib.sha256(text.encode()).hexdigest()


def test_evaluator_metrics_and_no_memory_access():
    from evaluation.memory_context_evaluator import MemoryContextEvaluator, MemoryContextEvidence, MemoryRecordEvidence
    item = MemoryRecordEvidence(record_hash=digest('r'), owner_hash=digest('U001'), scope='USER_PROFILE', expire_at=NOW+10)
    evidence = MemoryContextEvidence(case_id='good', subject_hash=digest('U001'), observed_at=NOW,
        returned=(item,), expected_record_hashes=(digest('r'),), expected_suppressed_record_hashes=(digest('old'),),
        request_hash=digest('query'), context_query_hash=digest('query'),
        proposal_expected_valid=True, proposal_accepted=True)
    with patch.object(ExistingMemoryReader, 'get_user_profile', side_effect=AssertionError('no reads')):
        evaluator = MemoryContextEvaluator()
        result = evaluator.evaluate([evidence])
        assert evaluator.evaluate([evidence]) == result
    assert all(result[k]['rate'] == 1.0 for k in ('memory_isolation', 'retrieval_coverage',
        'context_priority', 'update_precision', 'expiration_correctness'))
    assert result['leakage_rate']['rate'] == 0.0 and result['zero_leakage_verified_for_supplied_records']


def test_evaluator_detects_leak_conflict_expired_and_wrong_update():
    from evaluation.memory_context_evaluator import MemoryContextEvaluator, MemoryContextEvidence, MemoryRecordEvidence
    item = MemoryRecordEvidence(record_hash=digest('old'), owner_hash=digest('U002'), scope='USER_PROFILE', expire_at=NOW)
    evidence = MemoryContextEvidence(case_id='bad', subject_hash=digest('U001'), observed_at=NOW,
        returned=(item,), expected_record_hashes=(digest('r'),), expected_suppressed_record_hashes=(digest('old'),),
        request_hash=digest('new'), context_query_hash=digest('new'),
        proposal_expected_valid=False, proposal_accepted=True)
    result = MemoryContextEvaluator().evaluate([evidence])
    assert result['leakage_rate']['rate'] == 1 and not result['zero_leakage_verified_for_supplied_records']
    assert all(result[k]['rate'] == 0 for k in ('memory_isolation', 'retrieval_coverage',
        'context_priority', 'update_precision', 'expiration_correctness'))


def test_evaluator_empty_missing_and_unknown_not_success():
    from evaluation.memory_context_evaluator import MemoryContextEvaluator, MemoryContextEvidence
    evaluator = MemoryContextEvaluator()
    assert evaluator.evaluate([])['leakage_rate']['rate'] is None
    row = MemoryContextEvidence(case_id='missing', subject_hash=digest('U001'), observed_at=NOW)
    result = evaluator.evaluate([row], expected_case_ids=['missing', 'absent'])
    assert result['missing_cases'] == 1 and result['context_priority']['rate'] is None
    assert result['memory_isolation']['rate'] is None and not result['zero_leakage_verified_for_supplied_records']
    with pytest.raises(ValueError): evaluator.evaluate([row, row])


def test_context_direct_cross_user_construction_rejected():
    with pytest.raises(ValidationError): AgentContext(user_id='U001', current_query='手机', user_profile=(record(user='U002'),))


def test_expired_task_not_restored():
    task = TaskContext(user_id='U001', session_id='S', task_id='T', created_at=NOW-100, expire_at=NOW)
    assert build(FakeReader(task=task), session='S', task='T').task_context is None


def test_task_summary_preserved_as_data_never_current_query():
    task = TaskContext(user_id='U001', session_id='S', task_id='T', intent_summary='过去的预算5000',
        created_at=NOW-100, expire_at=NOW+100)
    output = build(FakeReader(task=task), session='S', task='T', query='现在预算10000手机',
                   current=intent('现在预算10000手机', price_max=10000.0))
    assert output.task_context.intent_summary == '过去的预算5000'
    assert output.current_query == '现在预算10000手机' and output.current_intent.price_max == 10000


def test_evidence_confidence_cannot_be_upgraded():
    proposal, evidence = proposal_and_evidence()
    evidence = evidence.model_copy(update={'confidence': 0.4})
    assert MemoryExtractor().extract(evidence).confidence == 0.4
    assert MemoryGuard().validate(proposal, evidence, principal(), expire_at=NOW+100).error_code == 'MEMORY_CONFIDENCE_ESCALATION'


def test_sqlite_session_ttl_and_history_limit(memory_db):
    with closing(sqlite3.connect(memory_db)) as conn, conn:
        for i in range(6):
            conn.execute('INSERT INTO session_turns(user_id,session_id,payload,created) VALUES(?,?,?,?)',
                ('U001', 'S', json.dumps({'need': '历史'+str(i)}), NOW-10+i))
        conn.execute('INSERT INTO session_turns(user_id,session_id,payload,created) VALUES(?,?,?,?)',
            ('U001', 'S', json.dumps({'need': '过期'}), NOW-1000))
    adapted = reader(memory_db, policy=ExistingMemoryReadPolicy(session_ttl_seconds=100, session_history_limit=2))
    needs = [r.value.text for r in run(adapted.get_session_context('U001', 'S')).records if r.key == 'need']
    assert needs == ['历史4', '历史5']


def test_sqlite_session_bad_payload_does_not_affect_other_user(memory_db):
    with closing(sqlite3.connect(memory_db)) as conn, conn:
        conn.executemany('INSERT INTO session_turns(user_id,session_id,payload,created) VALUES(?,?,?,?)',
            [('U001', 'S', '{', NOW-1), ('U002', 'S', json.dumps({'need': '合法历史'}), NOW-1)])
    bad = build(reader(memory_db), session='S', current=intent())
    assert bad.degraded and 'MEMORY_JSON_ERROR' in bad.error_codes and bad.conversation_context is None
    assert run(reader(memory_db).get_session_context('U002', 'S')).records[0].value.text == '合法历史'


def test_session_cutoff_blocks_old_turn_and_new_turn_remains(memory_db):
    with closing(sqlite3.connect(memory_db)) as conn, conn:
        conn.execute('INSERT INTO session_cutoffs VALUES(?,?,?)', ('U001', 'S', NOW-5))
        conn.executemany('INSERT INTO session_turns(user_id,session_id,payload,created) VALUES(?,?,?,?)',
            [('U001', 'S', json.dumps({'need': 'old'}), NOW-10), ('U001', 'S', json.dumps({'need': 'new'}), NOW-1)])
    assert run(reader(memory_db).get_session_context('U001', 'S')).records[0].value.text == 'new'


def test_sqlite_purchase_memory_requires_success_record(memory_db):
    from datetime import datetime, timezone
    created = datetime.fromtimestamp(NOW-10, timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
    with closing(sqlite3.connect(memory_db)) as conn, conn:
        conn.executemany('INSERT INTO orders VALUES(?,?,?,?,?)', [
            ('success', 'U001', 'P1', 'SUCCESS', created), ('failed', 'U001', 'P2', 'FAILED', created),
            ('foreign', 'U002', 'P3', 'SUCCESS', created)])
    rows = run(reader(memory_db).get_user_profile('U001'))
    assert len(rows) == 1 and rows[0].value.product_id == 'P1' and rows[0].value.event_type == 'purchase'


def test_no_production_runtime_import_or_writer_implementation():
    import ast
    root = Path(__file__).resolve().parents[1]/'memory'
    for file in root.rglob('*.py'):
        tree = ast.parse(file.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or '').startswith(('agents.', 'orchestrator.', 'services.query_workflow_service',
                    'services.planner', 'services.redis', 'services.mcp', 'services.order'))
    from memory.memory_reader import MemoryReader
    assert not any(hasattr(MemoryReader, name) for name in ('save', 'update', 'delete', 'write'))


def test_feedback_is_a_fact_not_a_permanent_preference():
    from memory.models import FeedbackValue
    value = FeedbackValue(product_id='Mac', feedback_type='like')
    proposal, evidence = proposal_and_evidence(source=Source.USER_FEEDBACK, key='feedback', value=value)
    result = MemoryGuard().validate(proposal, evidence, principal(), expire_at=NOW+100)
    assert result.success and result.approved_record.key == 'feedback'
    changed = proposal.model_copy(update={'key': 'favorite_brand', 'value': TermsValue(terms=('Apple',))})
    assert not MemoryGuard().validate(changed, evidence, principal(), expire_at=NOW+100).success
