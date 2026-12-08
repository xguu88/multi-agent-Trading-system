"""SQLite-atomic receipts: a lost acknowledgement is not a failed order."""
from __future__ import annotations
import hashlib
import json
import uuid
import time
from typing import Any
import structlog
from pydantic import ValidationError
from sqlalchemy import func, select, text, update, inspect
from sqlalchemy.exc import SQLAlchemyError
from models.database_models import InventoryModel, ProductModel
from models.order_models import OrderModel, OrderReceiptModel
from models.inventory_outbox import InventoryOutboxModel
from models.tool_schemas import PlaceOrderRequest
from services.database import DatabaseService
logger = structlog.get_logger()


class OrderService:
    def __init__(self, database_service=None, inventory_sync_service=None):
        self._owns_database = database_service is None
        self.database_service = database_service or DatabaseService()
        # Compatibility only: callers may still inject their old sync dependency.
        # Stage 2 never constructs, calls or owns a Redis publisher.
        self.inventory_sync_service = inventory_sync_service

    async def _migration_ready(self, *, producer=False):
        async with self.database_service.engine.connect() as connection:
            def valid(c):
                schema = inspect(c)
                if not schema.has_table('order_idempotency'):
                    return False
                primary = schema.get_pk_constraint('order_idempotency')['constrained_columns']
                columns = {col['name'] for col in schema.get_columns('order_idempotency')}
                ready = set(primary) == {'user_id', 'idempotency_key'} and set(OrderReceiptModel.__table__.columns.keys()) <= columns
                if producer:
                    ready = ready and schema.has_table('inventory') and schema.has_table('inventory_outbox')
                    if ready:
                        ready = 'version' in {col['name'] for col in schema.get_columns('inventory')} and set(InventoryOutboxModel.__table__.columns.keys()) <= {col['name'] for col in schema.get_columns('inventory_outbox')}
                return ready
            return await connection.run_sync(valid)

    @staticmethod
    def _result(receipt):
        result = dict(order_id=receipt.order_id, product_id=receipt.product_id,
                      quantity=receipt.quantity, status=receipt.status)
        if receipt.error:
            result['error'] = receipt.error
        if receipt.error_code:
            result['error_code'] = receipt.error_code
        return result

    async def get_order_status(self, user_id, idempotency_key):
        if not await self._migration_ready():
            return {'status': 'UNKNOWN', 'error_code': 'ORDER_MIGRATION_REQUIRED'}
        async with self.database_service.session_factory() as session:
            receipt = await session.get(OrderReceiptModel, (user_id, idempotency_key))
            if receipt is None:
                # Uncommitted work is invisible: NOT_FOUND is not proof of non-execution.
                return {'status': 'NOT_FOUND', 'error_code': 'ORDER_NO_COMMITTED_RECEIPT'}
            return {'status': receipt.status, 'order': self._result(receipt)}

    async def _commit(self, session):
        """Explicit acknowledgement boundary for fault injection and recovery."""
        await session.commit()

    async def create_order(self, user_id: str, product_id: str, quantity: int,
                           idempotency_key: str | None = None) -> dict[str, Any]:
        base = dict(product_id=product_id, quantity=quantity)
        try:
            PlaceOrderRequest(user_id=user_id, product_id=product_id,
                              quantity=quantity, idempotency_key=idempotency_key)
        except ValidationError as exc:
            # Known business rejection retains the legacy FAILED contract. A missing
            # operation key is instead NOT_EXECUTED and must be supplied by the caller.
            invalid_key = any(e['loc'] == ('idempotency_key',) for e in exc.errors(include_input=False))
            return {**base, 'status': 'NOT_EXECUTED' if invalid_key else 'FAILED',
                    'error_code': 'ORDER_INVALID_ARGUMENTS',
                    'error': 'user_id、product_id不能为空，quantity必须大于0'}
        if self.database_service.engine.dialect.name != 'sqlite':
            return {**base, 'status': 'NOT_EXECUTED', 'error_code': 'ORDER_DIALECT_UNSUPPORTED'}
        try:
            if not await self._migration_ready(producer=True):
                return {**base, 'status': 'NOT_EXECUTED', 'error_code': 'ORDER_MIGRATION_REQUIRED'}
        except SQLAlchemyError as exc:
            logger.warning('order.persistence_error', error_type=type(exc).__name__)
            return {**base, 'status': 'NOT_EXECUTED', 'error_code': 'ORDER_DATABASE_UNAVAILABLE'}
        fingerprint = hashlib.sha256(json.dumps([product_id, quantity], separators=(',', ':')).encode()).hexdigest()
        committing = started = False
        try:
            async with self.database_service.session_factory() as session:
                # Cross-engine SQLite writer serialization, plus composite primary key.
                await session.execute(text('BEGIN IMMEDIATE'))
                started = True
                receipt = await session.get(OrderReceiptModel, (user_id, idempotency_key))
                if receipt is not None:
                    if receipt.fingerprint != fingerprint:
                        return {**base, 'status': 'NOT_EXECUTED', 'error_code': 'IDEMPOTENCY_CONFLICT'}
                    return self._result(receipt)
                receipt = OrderReceiptModel(user_id=user_id, idempotency_key=idempotency_key,
                    fingerprint=fingerprint, order_id='ORD' + uuid.uuid4().hex.upper(),
                    product_id=product_id, quantity=quantity, status='FAILED')
                session.add(receipt)
                await session.flush()
                # Known rejections commit only FAILED receipt. Persistence errors
                # propagate to outer rollback; all four facts stay atomic.
                async with session.begin_nested():
                    product = await session.scalar(select(ProductModel).where(ProductModel.product_id == product_id))
                    if product is None:
                        receipt.error, receipt.error_code = '商品不存在', 'PRODUCT_NOT_FOUND'
                    else:
                        stock_result = await session.execute(update(InventoryModel).where(
                            InventoryModel.product_id == product_id, InventoryModel.stock >= quantity
                        ).values(stock=InventoryModel.stock - quantity,
                                 version=InventoryModel.version + 1, updated_time=func.now()))
                        if stock_result.rowcount != 1:
                            receipt.error, receipt.error_code = '库存不足', 'INSUFFICIENT_STOCK'
                        else:
                            changed = (await session.execute(select(
                                InventoryModel.stock, InventoryModel.version
                            ).where(InventoryModel.product_id == product_id))).one()
                            session.add(OrderModel(order_id=receipt.order_id, user_id=user_id,
                                product_id=product_id, quantity=quantity, status='SUCCESS'))
                            await session.flush()
                            now = time.time_ns() // 1_000_000
                            session.add(InventoryOutboxModel(event_id=uuid.uuid4().hex,
                                product_id=product_id, stock=changed.stock,
                                stock_version=changed.version, status='PENDING',
                                attempt_count=0, created_at=now, next_retry_at=now))
                            receipt.status = 'SUCCESS'
                await session.flush()
                result = self._result(receipt)
                committing = True
                await self._commit(session)
                return result
        except SQLAlchemyError as exc:
            logger.warning('order.persistence_error', error_type=type(exc).__name__)
            # No blind Redis compensation: commit might already have succeeded.
            unknown = committing or started
            return {**base, 'status': 'UNKNOWN' if unknown else 'NOT_EXECUTED',
                    'error_code': 'ORDER_OUTCOME_UNKNOWN' if unknown else 'ORDER_DATABASE_UNAVAILABLE'}

    async def close(self):
        if self._owns_database:
            await self.database_service.close()
