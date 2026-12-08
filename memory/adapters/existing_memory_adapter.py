"""Read-only projection of existing SQLite rows, not a new profile system.

Do NOT call MemoryStore.features/restore_session: they initialize and clean up
tables. Use a dedicated mode=ro connection and the old payload validators.
No default DB URL, CREATE/DELETE, experiment operation, Redis or lazy seeding.
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
import hashlib
from pathlib import Path
import sqlite3
import time
from types import SimpleNamespace

from pydantic import Field, TypeAdapter, ValidationError

from models.memory_schemas import SessionTurn
from services.memory_store import MemoryStore
from services.memory_validation import validate_memory_payload
from memory.models import (Contract, Identifier, MemoryRecord, MemoryScope, MemorySource,
    TermsValue, TextValue, BehaviorValue, RecommendationValue, RecommendedProduct,
    ConversationContext, MemoryLayerError)


class ExistingMemoryReadPolicy(Contract):
    memory_retention_days: int = Field(default=30, ge=7, le=365)
    session_ttl_seconds: int = Field(default=86400, ge=1, le=7*86400)
    session_history_limit: int = Field(default=5, ge=1, le=20)


class ExistingMemoryReader:
    def __init__(self, database_path: Path, *, policy: ExistingMemoryReadPolicy | None = None,
                 clock=time.time):
        self.path = Path(database_path).resolve()
        if not self.path.is_file():
            raise MemoryLayerError('MEMORY_DATABASE_MISSING')
        self.policy = ExistingMemoryReadPolicy.model_validate(
            (policy or ExistingMemoryReadPolicy()).model_dump())
        self.clock = clock

    @classmethod
    def from_existing(cls, store_or_runtime):
        """Extract only URL/policy/clock from an explicitly supplied old instance.

        Never creates/initializes MemoryStore or invokes RecommendationMemory.
        File-backed SQLite is required; :memory: cannot be shared this way.
        """
        store = getattr(store_or_runtime, 'store', store_or_runtime)
        url = store.engine.url
        if url.drivername != 'sqlite+aiosqlite' or not url.database or url.database == ':memory:':
            raise MemoryLayerError('MEMORY_DATABASE_UNSUPPORTED')
        policy = ExistingMemoryReadPolicy(**{k: getattr(store.settings, k)
            for k in ExistingMemoryReadPolicy.model_fields})
        return cls(Path(url.database), policy=policy, clock=store.clock)

    @contextmanager
    def _connection(self):
        conn = None
        try:
            conn = sqlite3.connect(self.path.as_uri()+'?mode=ro', uri=True, timeout=1)
            conn.row_factory = sqlite3.Row
            conn.execute('PRAGMA query_only=ON')
            conn.execute('BEGIN')
            yield conn
        except sqlite3.DatabaseError:
            raise MemoryLayerError('MEMORY_READ_UNAVAILABLE') from None
        finally:
            if conn is not None:
                conn.close()  # Dedicated read transaction; never COMMIT writes.

    @staticmethod
    def _id(*parts):
        return hashlib.sha256('\0'.join(str(p) for p in parts).encode()).hexdigest()

    def _profile(self, user_id, now):
        retention = self.policy.memory_retention_days*86400
        records = []
        with self._connection() as conn:
            cutoff_row = conn.execute('SELECT cutoff FROM memory_cutoffs WHERE user_id=?', (user_id,)).fetchone()
            cutoff = cutoff_row['cutoff'] if cutoff_row else None
            scope = 'user_id=? AND occurred>=? AND occurred<=? AND (? IS NULL OR occurred>?)'
            params = (user_id, now-retention, now, cutoff, cutoff)
            pref = conn.execute('SELECT event_id,kind,payload,occurred FROM memory_events WHERE '+scope+
                " AND kind='preference' ORDER BY occurred DESC,event_id DESC LIMIT 1", params).fetchone()
            recent = conn.execute('SELECT event_id,kind,payload,occurred FROM memory_events WHERE '+scope+
                " AND ((kind='view' AND occurred>=?) OR (kind='click' AND occurred>=?)) "
                'ORDER BY occurred DESC,event_id DESC LIMIT 20', params+(now-86400, now-3600)).fetchall()
            for row in ([pref] if pref else [])+recent:
                # Preserve legacy schema-version, JSON, row identity and event-kind checks.
                event = MemoryStore._validate_behavior_row(SimpleNamespace(**dict(row)), user_id)
                preference = row['kind'] == 'preference'
                lifetime = retention if preference else 86400 if row['kind'] == 'view' else 3600
                records.append(MemoryRecord(id=self._id('event', user_id, row['event_id']), user_id=user_id,
                    scope=MemoryScope.USER_PROFILE,
                    key='preferred_categories' if preference else 'recent_behavior',
                    value=TermsValue(terms=tuple(event.categories)) if preference else BehaviorValue(
                        event_type=row['kind'], product_id=event.product_id, occurred_at=float(row['occurred'])),
                    source=MemorySource.USER_EXPLICIT if preference else MemorySource.SYSTEM_OBSERVED,
                    confidence=0.0, created_at=float(row['occurred']),
                    expire_at=float(row['occurred'])+min(retention, lifetime)))
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='orders'").fetchone():
                # Authoritative success records only. No client purchase assertions.
                rows = conn.execute("SELECT order_id,product_id,CAST(strftime('%s',created_time) AS REAL) ts "
                    "FROM orders WHERE user_id=? AND status='SUCCESS' AND ts>? AND ts<=? "
                    'ORDER BY ts DESC,order_id DESC LIMIT 10',
                    (user_id, max(now-7*86400, cutoff if cutoff is not None else -1), now)).fetchall()
                for row in rows:
                    records.append(MemoryRecord(id=self._id('order', user_id, row['order_id']), user_id=user_id,
                        scope=MemoryScope.USER_PROFILE, key='recent_behavior',
                        value=BehaviorValue(event_type='purchase', product_id=row['product_id'], occurred_at=row['ts']),
                        source=MemorySource.SYSTEM_OBSERVED, confidence=0.0,
                        created_at=row['ts'], expire_at=row['ts']+7*86400))
        return tuple(records) or None

    def _session(self, user_id, session_id, now):
        ttl = self.policy.session_ttl_seconds
        with self._connection() as conn:
            user_cut = conn.execute('SELECT cutoff FROM memory_cutoffs WHERE user_id=?', (user_id,)).fetchone()
            session_cut = conn.execute('SELECT cutoff FROM session_cutoffs WHERE user_id=? AND session_id=?',
                                       (user_id, session_id)).fetchone()
            cutoff = max([r['cutoff'] for r in (user_cut, session_cut) if r] or [-1.0])
            rows = conn.execute('SELECT id,payload,created FROM session_turns WHERE user_id=? AND session_id=? '
                'AND created>=? AND created>? AND created<=? ORDER BY id DESC LIMIT ?',
                (user_id, session_id, now-ttl, cutoff, now, self.policy.session_history_limit)).fetchall()
        records = []
        for row in reversed(rows):
            turn = validate_memory_payload(row['payload'], SessionTurn, 'session', encoded=True)
            for key, value, source in [
                ('need', TextValue(text=turn.need), MemorySource.USER_EXPLICIT),
                ('recommendation_summary', RecommendationValue(products=tuple(RecommendedProduct(
                    product_id=p.id, category=p.category, price=p.price) for p in turn.recommendations)),
                 MemorySource.SYSTEM_OBSERVED)]:
                records.append(MemoryRecord(id=self._id('session', user_id, session_id, row['id'], key),
                    user_id=user_id, session_id=session_id, scope=MemoryScope.SESSION, key=key,
                    value=value, source=source, confidence=0.0,
                    created_at=float(row['created']), expire_at=float(row['created'])+ttl))
        return ConversationContext(user_id=user_id, session_id=session_id, records=tuple(records)) if records else None

    async def get_user_profile(self, user_id):
        TypeAdapter(Identifier).validate_python(user_id, strict=True)
        try:
            return await asyncio.to_thread(self._profile, user_id, float(self.clock()))
        except ValidationError:
            raise MemoryLayerError('MEMORY_RECORD_INVALID') from None

    async def get_session_context(self, user_id, session_id):
        for value in (user_id, session_id): TypeAdapter(Identifier).validate_python(value, strict=True)
        try:
            return await asyncio.to_thread(self._session, user_id, session_id, float(self.clock()))
        except ValidationError:
            raise MemoryLayerError('MEMORY_RECORD_INVALID') from None

    async def get_task_context(self, user_id, task_id):
        # Task Memory has no persistence implementation in this stage.
        for value in (user_id, task_id): TypeAdapter(Identifier).validate_python(value, strict=True)
        return None
