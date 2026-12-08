"""SQLite-backed memory and attribution, additive tables in the existing database.

SQLite serializes write transactions with BEGIN IMMEDIATE. No Python read/modify/
write counters, no dependence on Redis durability, no order/inventory mutation.
"""
from contextlib import asynccontextmanager
import hashlib
import json
import random
import time
import uuid

from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from config import get_settings
from models.memory_schemas import StrategyStatus, SessionTurn, StoredBehaviorPayload
from services.memory_validation import (
    MemoryPayloadError, validate_memory_payload, validate_feature_snapshot,
)


DDL = (
    "CREATE TABLE IF NOT EXISTS memory_events (event_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, kind TEXT NOT NULL, payload TEXT NOT NULL, occurred REAL NOT NULL)",
    "CREATE INDEX IF NOT EXISTS memory_events_user_time ON memory_events(user_id, occurred)",
    "CREATE TABLE IF NOT EXISTS memory_event_receipts (event_id TEXT PRIMARY KEY, user_hash TEXT NOT NULL, payload_hash TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS memory_cutoffs (user_id TEXT PRIMARY KEY, cutoff REAL NOT NULL)",
    "CREATE TABLE IF NOT EXISTS session_turns (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, session_id TEXT NOT NULL, payload TEXT NOT NULL, created REAL NOT NULL)",
    "CREATE INDEX IF NOT EXISTS session_turns_owner ON session_turns(user_id, session_id, created)",
    "CREATE TABLE IF NOT EXISTS session_cutoffs (user_id TEXT NOT NULL, session_id TEXT NOT NULL, cutoff REAL NOT NULL, PRIMARY KEY(user_id,session_id))",
    "CREATE TABLE IF NOT EXISTS strategy_posteriors (experiment TEXT NOT NULL, group_name TEXT NOT NULL, alpha INTEGER NOT NULL, beta INTEGER NOT NULL, PRIMARY KEY(experiment, group_name))",
    "CREATE TABLE IF NOT EXISTS strategy_assignments (id TEXT PRIMARY KEY, user_id TEXT NOT NULL, scope TEXT NOT NULL, mode TEXT NOT NULL, group_name TEXT NOT NULL, expires REAL NOT NULL, UNIQUE(user_id, scope, mode))",
    "CREATE TABLE IF NOT EXISTS strategy_exposures (id TEXT PRIMARY KEY, assignment_id TEXT NOT NULL, user_id TEXT NOT NULL, experiment TEXT NOT NULL, group_name TEXT NOT NULL, strategy TEXT NOT NULL, products TEXT NOT NULL, created REAL NOT NULL, expires REAL NOT NULL, outcome TEXT NOT NULL DEFAULT 'pending')",
    "CREATE INDEX IF NOT EXISTS strategy_exposures_expiry ON strategy_exposures(outcome, expires)",
    "CREATE TABLE IF NOT EXISTS strategy_feedback (event_id TEXT PRIMARY KEY, exposure_id TEXT NOT NULL, user_id TEXT NOT NULL, kind TEXT NOT NULL, product_id TEXT NOT NULL, order_id TEXT UNIQUE, created REAL NOT NULL)",
)


class AttributionError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


class MemoryStore:
    EXPERIMENT = "recommend_rules_v1"
    STRATEGIES = {"control": "relevance", "treatment_value": "value"}

    def __init__(self, database_url=None, settings=None, clock=time.time, rng=None):
        self.settings = settings or get_settings()
        url = database_url or self.settings.database_url
        if not url.startswith("sqlite+aiosqlite:"):
            raise ValueError("memory/attribution currently requires the project's SQLite database")
        self.engine = create_async_engine(url, poolclass=NullPool, connect_args={"timeout": 10})
        self.clock = clock
        self.rng = rng or random.SystemRandom()
        self.ready = False

    async def initialize(self):
        if self.ready:
            return
        # IF NOT EXISTS is an additive, idempotent migration, never reseeds products.
        async with self.engine.begin() as conn:
            for statement in DDL:
                await conn.execute(text(statement))
            for group in self.STRATEGIES:
                await conn.execute(text("INSERT OR IGNORE INTO strategy_posteriors VALUES (:e,:g,2,2)"),
                                   {"e": self.EXPERIMENT, "g": group})
        self.ready = True

    @asynccontextmanager
    async def transaction(self):
        await self.initialize()
        async with self.engine.connect() as conn:
            await conn.execute(text("BEGIN IMMEDIATE"))
            try:
                yield conn
                await conn.commit()
            except BaseException:
                await conn.rollback()
                raise

    async def close(self):
        await self.engine.dispose()

    async def cleanup_memory(self, conn):
        now = self.clock()
        await conn.execute(text("DELETE FROM memory_events WHERE occurred < :cut"),
                           {"cut": now - max(7, self.settings.memory_retention_days) * 86400})
        await conn.execute(text("DELETE FROM session_turns WHERE created < :cut"),
                           {"cut": now - max(1, self.settings.session_ttl_seconds)})
        await conn.execute(text("DELETE FROM strategy_assignments WHERE expires < :now"), {"now": now})

    async def record_event(self, event):
        payload = event.model_dump(mode="json")
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        digest = hashlib.sha256(encoded.encode()).hexdigest()
        owner = hashlib.sha256(event.user_id.encode()).hexdigest()
        occurred = event.occurred_at.timestamp() if event.occurred_at else self.clock()
        async with self.transaction() as conn:
            await self.cleanup_memory(conn)
            existing = (await conn.execute(text("SELECT user_hash,payload_hash FROM memory_event_receipts WHERE event_id=:id"),
                                           {"id": event.event_id})).first()
            if existing:
                if existing.user_hash != owner or existing.payload_hash != digest:
                    raise AttributionError("EVENT_ID_CONFLICT")
                return "duplicate"
            # Reject replay of a pre-clear event even if its id was removed.
            cutoff = await conn.scalar(text("SELECT cutoff FROM memory_cutoffs WHERE user_id=:u"), {"u": event.user_id})
            if cutoff and occurred <= cutoff:
                raise AttributionError("EVENT_BEFORE_CLEAR")
            await conn.execute(text("INSERT INTO memory_events VALUES (:id,:u,:kind,:p,:t)"),
                               {"id": event.event_id, "u": event.user_id, "kind": event.event_type,
                                "p": encoded, "t": occurred})
            await conn.execute(text("INSERT INTO memory_event_receipts VALUES (:id,:u,:p)"),
                               {"id": event.event_id, "u": owner, "p": digest})
        return "saved"

    async def features(self, user_id):
        now = self.clock()
        async with self.transaction() as conn:
            await self.cleanup_memory(conn)
            cutoff = await conn.scalar(text("SELECT cutoff FROM memory_cutoffs WHERE user_id=:u"), {"u": user_id})
            params = {"u": user_id, "cutoff": cutoff,
                      "retained": now - max(7, self.settings.memory_retention_days) * 86400,
                      "view_start": now - 86400, "click_start": now - 3600}
            # Fixed SQL fragments only; all user/time values remain bound parameters.
            scope = "user_id=:u AND occurred>=:retained AND (:cutoff IS NULL OR occurred>:cutoff)"
            columns = "event_id,kind,payload,occurred"

            # Aggregation must not turn unvalidated persisted JSON into trusted facts.
            # Page this user's indexed, retained range in bounded batches, rather
            # than loading the entire history or validating only the latest sample.
            # The same transaction keeps validation and subsequent reads consistent.
            has_events = False
            after = ""
            while True:
                # Keyset pagination (not OFFSET). Buffered bounded reads close the
                # SQLite cursor before validation can raise; no retained streaming
                # cursor/lock in an exception traceback on the next request.
                batch = (await conn.execute(text(
                    f"SELECT {columns} FROM memory_events WHERE {scope} {after} "
                    "ORDER BY occurred,event_id LIMIT 256"), params)).all()
                if not batch:
                    break
                for row in batch:
                    self._validate_behavior_row(row, user_id)
                    has_events = True
                params.update(after_time=batch[-1].occurred, after_id=batch[-1].event_id)
                after = "AND (occurred,event_id) > (:after_time,:after_id)"
                del batch

            preference = (await conn.execute(text(
                f"SELECT {columns} FROM memory_events WHERE {scope} AND kind='preference' "
                "ORDER BY occurred DESC,event_id DESC LIMIT 1"), params)).first()
            prefs = self._validate_behavior_row(preference, user_id).categories if preference else []
            counts = (await conn.execute(text(
                "SELECT COUNT(CASE WHEN kind='view' THEN 1 END) AS views, "
                "COUNT(CASE WHEN kind='click' AND occurred>=:click_start THEN 1 END) AS clicks "
                f"FROM memory_events WHERE {scope} AND occurred>=:view_start"), params)).one()
            recent = (await conn.execute(text(
                f"SELECT {columns} FROM memory_events WHERE {scope} AND kind='view' "
                "AND occurred>=:view_start ORDER BY occurred DESC,event_id DESC LIMIT 20"), params)).all()
            views = [self._validate_behavior_row(row, user_id).product_id for row in recent]
            orders = []
            if await conn.scalar(text("SELECT name FROM sqlite_master WHERE type='table' AND name='orders'")):
                orders = (await conn.execute(text("SELECT product_id,created_time FROM orders WHERE user_id=:u AND status='SUCCESS' AND CAST(strftime('%s',created_time) AS REAL) >= :cut ORDER BY created_time DESC LIMIT 100"),
                                            {"u": user_id, "cut": max(cutoff or 0, self.clock() - 7 * 86400)})).all()
        purchases = [r.product_id for r in orders]
        return validate_feature_snapshot({"user_id": user_id, "source": "sqlite_history",
                "explicit_preferences": {"categories": prefs},
                "historical_behavior": {"recent_views": views, "recent_purchases": purchases[:10]},
                "recent_views": views, "recent_purchases": purchases[:10],
                "view_count_24h": counts.views, "click_count_1h": counts.clicks,
                "purchase_count_7d": len(purchases), "cold_start": not has_events and not orders}, user_id)

    @staticmethod
    def _validate_behavior_row(row, user_id):
        # Preserve I-04's read contract, including legal legacy payloads. A bad
        # row rejects the whole snapshot; no silent skipping or invented facts.
        event = validate_memory_payload(row.payload, StoredBehaviorPayload, "history", encoded=True)
        if (event.user_id not in (None, user_id) or
                event.event_id not in (None, row.event_id)):
            raise MemoryPayloadError("MEMORY_OWNER_MISMATCH", "history")
        if (row.kind not in {"view", "click", "preference"} or
                event.event_type not in (None, row.kind)):
            raise MemoryPayloadError("MEMORY_SCHEMA_ERROR", "history")
        if row.kind == "preference":
            valid = bool(event.categories) and event.product_id is None
            valid = valid and all(c.strip() and len(c) <= 100 for c in event.categories)
        else:
            valid = bool(event.product_id) and not event.categories
        if not valid:
            raise MemoryPayloadError("MEMORY_SCHEMA_ERROR", "history")
        return event

    async def restore_session(self, user_id, session_id):
        if not session_id:
            return []
        async with self.transaction() as conn:
            await self.cleanup_memory(conn)
            rows = (await conn.execute(text("SELECT payload FROM session_turns WHERE user_id=:u AND session_id=:s ORDER BY id DESC LIMIT :n"),
                                       {"u": user_id, "s": session_id, "n": max(1, min(20, self.settings.session_history_limit))})).all()
        return [validate_memory_payload(row.payload, SessionTurn, "session", encoded=True).model_dump(
            exclude={"schema_version": True, "recommendations": {"__all__": {"schema_version"}}})
            for row in reversed(rows)]

    async def save_session(self, user_id, session_id, query, products, preferences=None, prepared_at=None):
        if not session_id:
            return
        payload = json.dumps({"need": query, "explicit_preferences": (preferences or [])[:10],
                              "recommendations": [{"id": p.product_id, "category": p.category, "price": p.price} for p in products[:20]]}, ensure_ascii=False)
        async with self.transaction() as conn:
            await self.cleanup_memory(conn)
            cleared = await conn.scalar(text("SELECT cutoff FROM session_cutoffs WHERE user_id=:u AND session_id=:s"), {"u": user_id, "s": session_id}) or 0
            user_clear = await conn.scalar(text("SELECT cutoff FROM memory_cutoffs WHERE user_id=:u"), {"u": user_id}) or 0
            if prepared_at is not None and prepared_at <= max(cleared, user_clear):
                return  # An in-flight pre-clear request must not resurrect memory.
            await conn.execute(text("INSERT INTO session_turns(user_id,session_id,payload,created) VALUES (:u,:s,:p,:t)"),
                               {"u": user_id, "s": session_id, "p": payload, "t": self.clock()})
            await conn.execute(text("DELETE FROM session_turns WHERE user_id=:u AND session_id=:s AND id NOT IN (SELECT id FROM session_turns WHERE user_id=:u AND session_id=:s ORDER BY id DESC LIMIT :n)"),
                               {"u": user_id, "s": session_id, "n": max(1, min(20, self.settings.session_history_limit))})

    async def clear_session(self, user_id, session_id):
        async with self.transaction() as conn:
            await conn.execute(text("INSERT INTO session_cutoffs VALUES (:u,:s,:t) ON CONFLICT(user_id,session_id) DO UPDATE SET cutoff=excluded.cutoff"), {"u": user_id, "s": session_id, "t": self.clock()})
            await conn.execute(text("DELETE FROM session_turns WHERE user_id=:u AND session_id=:s"), {"u": user_id, "s": session_id})
            await conn.execute(text("DELETE FROM strategy_assignments WHERE user_id=:u AND scope=:s AND mode='thompson'"), {"u": user_id, "s": "session:" + session_id})

    async def clear_user(self, user_id):
        async with self.transaction() as conn:
            await conn.execute(text("DELETE FROM memory_events WHERE user_id=:u"), {"u": user_id})
            await conn.execute(text("DELETE FROM session_turns WHERE user_id=:u"), {"u": user_id})
            await conn.execute(text("INSERT INTO memory_cutoffs VALUES (:u,:t) ON CONFLICT(user_id) DO UPDATE SET cutoff=excluded.cutoff"), {"u": user_id, "t": self.clock()})
        # Orders and experiment audit records intentionally remain business data.

    async def assign(self, user_id, session_id, request_id):
        if not self.settings.ab_test_enabled:
            return StrategyStatus(mode="disabled"), None
        mode = self.settings.experiment_mode
        if mode not in {"fixed", "thompson"}:
            raise ValueError("experiment_mode must be fixed or thompson")
        scope = "fixed" if mode == "fixed" else ("session:" + session_id if session_id else "request:" + request_id)
        async with self.transaction() as conn:
            await self.cleanup_memory(conn)
            row = (await conn.execute(text("SELECT id,group_name FROM strategy_assignments WHERE user_id=:u AND scope=:s AND mode=:m"), {"u": user_id, "s": scope, "m": mode})).first()
            if row:
                group, assignment_id = row.group_name, row.id
            else:
                groups = list(self.STRATEGIES)
                if mode == "fixed":
                    bucket = int(hashlib.sha256((self.EXPERIMENT + ':' + user_id).encode()).hexdigest()[:8], 16) % 100
                    group = groups[0 if bucket < 50 else 1]
                else:
                    posteriors = (await conn.execute(text("SELECT group_name,alpha,beta FROM strategy_posteriors WHERE experiment=:e ORDER BY group_name"), {"e": self.EXPERIMENT})).all()
                    if self.rng.random() < max(0, min(1, self.settings.experiment_exploration)):
                        group = self.rng.choice(groups)
                    else:
                        group = max(posteriors, key=lambda r: self.rng.betavariate(r.alpha, r.beta)).group_name
                assignment_id = uuid.uuid4().hex
                expires = self.clock() + max(1, self.settings.session_ttl_seconds) if mode == "thompson" else 1e30
                await conn.execute(text("INSERT INTO strategy_assignments VALUES (:id,:u,:s,:m,:g,:t)"),
                                   {"id": assignment_id, "u": user_id, "s": scope, "m": mode, "g": group, "t": expires})
        return StrategyStatus(mode=mode, group=group, strategy=self.STRATEGIES[group]), assignment_id

    async def expose(self, user_id, assignment_id, strategy, products):
        if not assignment_id or not products:
            return None
        eid = uuid.uuid4().hex
        async with self.transaction() as conn:
            owner = (await conn.execute(text("SELECT user_id,group_name FROM strategy_assignments WHERE id=:id"), {"id": assignment_id})).first()
            if not owner or owner.user_id != user_id or self.STRATEGIES[owner.group_name] != strategy:
                raise AttributionError("STRATEGY_NOT_ASSIGNED")
            await conn.execute(text("INSERT INTO strategy_exposures(id,assignment_id,user_id,experiment,group_name,strategy,products,created,expires) VALUES (:id,:a,:u,:e,:g,:s,:p,:t,:x)"),
                               {"id": eid, "a": assignment_id, "u": user_id, "e": self.EXPERIMENT,
                                "g": owner.group_name, "s": strategy, "p": json.dumps([p.product_id for p in products]),
                                "t": self.clock(), "x": self.clock() + max(1, self.settings.experiment_window_seconds)})
        return eid

    async def feedback(self, event):
        now = self.clock()
        async with self.transaction() as conn:
            old = (await conn.execute(text("SELECT * FROM strategy_feedback WHERE event_id=:id"), {"id": event.event_id})).mappings().first()
            if old:
                if any(old[k] != getattr(event, k) for k in ("exposure_id", "user_id", "kind", "product_id", "order_id")):
                    raise AttributionError("EVENT_ID_CONFLICT")
                return "duplicate"
            row = (await conn.execute(text("SELECT * FROM strategy_exposures WHERE id=:id AND user_id=:u"), {"id": event.exposure_id, "u": event.user_id})).mappings().first()
            if not row or event.product_id not in json.loads(row["products"]):
                raise AttributionError("INVALID_EXPOSURE")
            if row["outcome"] != "pending":
                return "already_rewarded" if row["outcome"] == "success" else self._expired()
            if now > row["expires"]:
                raise AttributionError("ATTRIBUTION_EXPIRED")
            if event.kind == "purchase":
                if not await conn.scalar(text("SELECT name FROM sqlite_master WHERE name='orders'")):
                    raise AttributionError("UNVERIFIED_PURCHASE")
                order = (await conn.execute(text("SELECT user_id,product_id,status,strftime('%s',created_time) AS ts FROM orders WHERE order_id=:o"), {"o": event.order_id})).first()
                if not order or order.user_id != event.user_id or order.product_id != event.product_id or order.status != "SUCCESS" or not row["created"] - 1 <= float(order.ts or 0) <= row["expires"]:
                    raise AttributionError("UNVERIFIED_PURCHASE")
                if await conn.scalar(text("SELECT event_id FROM strategy_feedback WHERE order_id=:o"), {"o": event.order_id}):
                    raise AttributionError("ORDER_ALREADY_ATTRIBUTED")
            rewards = await conn.scalar(text("SELECT count(*) FROM strategy_feedback WHERE user_id=:u AND created>=:t"), {"u": event.user_id, "t": now - 86400})
            if rewards >= max(1, self.settings.experiment_daily_reward_limit):
                raise AttributionError("REWARD_RATE_LIMIT")
            await conn.execute(text("INSERT INTO strategy_feedback VALUES (:id,:x,:u,:k,:p,:o,:t)"),
                               {"id": event.event_id, "x": event.exposure_id, "u": event.user_id,
                                "k": event.kind, "p": event.product_id, "o": event.order_id, "t": now})
            await conn.execute(text("UPDATE strategy_exposures SET outcome='success' WHERE id=:id AND outcome='pending'"), {"id": event.exposure_id})
            await conn.execute(text("UPDATE strategy_posteriors SET alpha=alpha+1 WHERE experiment=:e AND group_name=:g"), {"e": row["experiment"], "g": row["group_name"]})
        return "updated"

    @staticmethod
    def _expired():
        raise AttributionError("ATTRIBUTION_EXPIRED")

    async def settle(self):
        # Invoked by requests and a repeatable administrative script, not an unauthenticated API.
        async with self.transaction() as conn:
            rows = (await conn.execute(text("SELECT id,experiment,group_name FROM strategy_exposures WHERE outcome='pending' AND expires<:now"), {"now": self.clock()})).all()
            for row in rows:
                await conn.execute(text("UPDATE strategy_exposures SET outcome='failure' WHERE id=:id AND outcome='pending'"), {"id": row.id})
                await conn.execute(text("UPDATE strategy_posteriors SET beta=beta+1 WHERE experiment=:e AND group_name=:g"), {"e": row.experiment, "g": row.group_name})
        return len(rows)

    async def stats(self):
        await self.initialize()
        async with self.engine.connect() as conn:
            rows = (await conn.execute(text("SELECT * FROM strategy_posteriors WHERE experiment=:e"), {"e": self.EXPERIMENT})).mappings().all()
        return [dict(r) for r in rows]
