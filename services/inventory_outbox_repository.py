"""SQLite-only isolated repository. No DDL, Redis, worker or automatic recovery."""
from contextlib import asynccontextmanager
import re
import time
import uuid
from sqlalchemy import inspect, select, text, update
from models.inventory_outbox_stage41 import InventoryOutboxEvent as Event, OutboxState
from services.database import DatabaseService


class OutboxSchemaError(ValueError):
    pass


class OutboxConflictError(ValueError):
    pass


def _integer(value, maximum=2**63-1):
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError('OUTBOX_INVALID_INTEGER')
    return value


def _identifier(value):
    if not isinstance(value,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}',value):
        raise ValueError('OUTBOX_INVALID_IDENTIFIER')
    return value


class InventoryOutboxRepository:
    def __init__(self, database: DatabaseService, *, clock_ms=None, max_attempts=20):
        if database.engine.dialect.name != 'sqlite':
            raise ValueError('OUTBOX_SQLITE_REQUIRED')
        self.database = database
        self.clock_ms = clock_ms or (lambda:time.time_ns()//1_000_000)
        self.max_attempts = _integer(max_attempts,100)
        if not self.max_attempts: raise ValueError('OUTBOX_INVALID_MAX_ATTEMPTS')

    @staticmethod
    def _require_schema(connection):
        schema=inspect(connection)
        if not schema.has_table(Event.__tablename__):
            raise OutboxSchemaError('OUTBOX_STAGE41_SCHEMA_REQUIRED')
        actual={c['name']:''.join(c['sqltext'].split()).lower() for c in schema.get_check_constraints(Event.__tablename__)}
        expected={c.name:''.join(str(c.sqltext).split()).lower() for c in Event.__table__.constraints if hasattr(c,'sqltext')}
        columns={c['name'] for c in schema.get_columns(Event.__tablename__)}
        if columns != set(Event.__table__.columns.keys()) or any(actual.get(k)!=v for k,v in expected.items()):
            raise OutboxSchemaError('OUTBOX_STAGE41_SCHEMA_INCOMPATIBLE')
        unique={tuple(c['column_names']) for c in schema.get_unique_constraints(Event.__tablename__)}
        foreign=schema.get_foreign_keys(Event.__tablename__)
        if (schema.get_pk_constraint(Event.__tablename__)['constrained_columns']!=['event_id']
            or ('product_id','stock_version') not in unique
            or not any(f['constrained_columns']==['product_id'] and f['referred_table']=='inventory'
                       and f['referred_columns']==['product_id'] and f['options'].get('ondelete')=='RESTRICT' for f in foreign)):
            raise OutboxSchemaError('OUTBOX_STAGE41_SCHEMA_INCOMPATIBLE')

    @asynccontextmanager
    async def _transaction(self):
        async with self.database.session_factory() as session:
            await session.execute(text('BEGIN IMMEDIATE'))
            connection=await session.connection()
            await connection.run_sync(self._require_schema)
            yield session
            await session.commit()
        # Exceptions propagate; session context rolls back. No blanket catch.

    async def create_event(self, product_id: str, stock: int, stock_version: int,
                           event_id: str | None = None) -> Event:
        product_id=_identifier(product_id);stock=_integer(stock);stock_version=_integer(stock_version)
        event_id=_identifier(event_id) if event_id is not None else uuid.uuid4().hex
        async with self._transaction() as s:
            now=_integer(self.clock_ms())
            existing=await s.get(Event,event_id)
            if existing is None:
                existing=await s.scalar(select(Event).where(Event.product_id==product_id,Event.stock_version==stock_version))
            if existing is not None:
                if (existing.product_id,existing.stock,existing.stock_version)!=(product_id,stock,stock_version):
                    raise OutboxConflictError('OUTBOX_EVENT_CONFLICT')
                return existing
            event=Event(event_id=event_id,product_id=product_id,stock=stock,stock_version=stock_version,
                        status=OutboxState.PENDING.value,attempt_count=0,created_at=now,next_retry_at=now)
            s.add(event);await s.flush()
            return event

    async def claim_batch(self, batch_size=100, *, processing_timeout_ms=30_000) -> list[Event]:
        _integer(batch_size,100);_integer(processing_timeout_ms,300_000)
        if not batch_size or not processing_timeout_ms:raise ValueError('OUTBOX_INVALID_CLAIM_LIMIT')
        async with self._transaction() as s:
            now=_integer(self.clock_ms());until=_integer(now+processing_timeout_ms)
            rows=list((await s.scalars(select(Event).where(
                Event.status.in_((OutboxState.PENDING.value,OutboxState.FAILED.value)),
                Event.next_retry_at<=now,Event.attempt_count<self.max_attempts
            ).order_by(Event.next_retry_at,Event.created_at,Event.event_id).limit(batch_size))).all())
            for row in rows:
                row.status=OutboxState.PROCESSING.value;row.attempt_count+=1
                row.lease_token=uuid.uuid4().hex;row.lease_until=until
            await s.flush()
            return rows

    @staticmethod
    def _owned(event_id, lease_token, now):
        return (Event.event_id==_identifier(event_id),Event.lease_token==_identifier(lease_token),
                Event.status==OutboxState.PROCESSING.value,Event.lease_until>now)

    async def mark_delivered(self, event_id: str, lease_token: str) -> bool:
        async with self._transaction() as s:
            now=_integer(self.clock_ms())
            result=await s.execute(update(Event).where(*self._owned(event_id,lease_token,now)).values(
                status=OutboxState.DELIVERED.value,delivered_at=now,lease_token=None,lease_until=None,last_error_code=None))
            return result.rowcount==1

    async def mark_failed(self, event_id: str, lease_token: str, error_code: str,
                          *, retry_delay_ms=1000, terminal=False) -> bool:
        if not isinstance(error_code,str) or not re.fullmatch('[A-Z][A-Z0-9_]{0,63}',error_code):
            raise ValueError('OUTBOX_INVALID_ERROR_CODE')
        if type(terminal) is not bool:raise ValueError('OUTBOX_INVALID_TERMINAL_FLAG')
        _integer(retry_delay_ms,86_400_000)
        async with self._transaction() as s:
            now=_integer(self.clock_ms());retry=_integer(now+retry_delay_ms)
            row=await s.scalar(select(Event).where(*self._owned(event_id,lease_token,now)))
            if row is None:return False
            row.status=OutboxState.DEAD.value if terminal or row.attempt_count>=self.max_attempts else OutboxState.FAILED.value
            row.next_retry_at=retry if row.status==OutboxState.FAILED.value else now
            row.lease_token=None;row.lease_until=None;row.last_error_code=error_code
            return True

    async def recover_stuck_processing(self, batch_size=100) -> int:
        _integer(batch_size,100)
        if not batch_size:raise ValueError('OUTBOX_INVALID_RECOVERY_LIMIT')
        async with self._transaction() as s:
            now=_integer(self.clock_ms())
            rows=list((await s.scalars(select(Event).where(Event.status==OutboxState.PROCESSING.value,
                Event.lease_until<=now).order_by(Event.lease_until,Event.event_id).limit(batch_size))).all())
            for row in rows:
                row.status=OutboxState.DEAD.value if row.attempt_count>=self.max_attempts else OutboxState.FAILED.value
                row.next_retry_at=now;row.lease_token=None;row.lease_until=None
                row.last_error_code='PROCESSING_LEASE_EXPIRED'
            return len(rows)
