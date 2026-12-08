"""Manual append-only migration: back up DB and stop writers before production use.

Creates ONLY order_idempotency. Never seeds or changes inventory/existing orders.
"""
import asyncio
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sqlalchemy import inspect
from models.order_models import OrderReceiptModel
from services.database import DatabaseService


async def migrate(database):
    async with database.engine.begin() as connection:
        await connection.run_sync(lambda c: OrderReceiptModel.__table__.create(c, checkfirst=True))
        primary = await connection.run_sync(lambda c: inspect(c).get_pk_constraint('order_idempotency'))
        if set(primary['constrained_columns']) != {'user_id', 'idempotency_key'}:
            raise RuntimeError('Unexpected idempotency primary key; manual inspection required')
        columns = await connection.run_sync(lambda c: inspect(c).get_columns('order_idempotency'))
        if {c['name'] for c in columns} != set(OrderReceiptModel.__table__.columns.keys()):
            raise RuntimeError('Unexpected idempotency columns; manual inspection required')
        unique = await connection.run_sync(lambda c: inspect(c).get_unique_constraints('order_idempotency'))
        if not any(c['column_names'] == ['order_id'] for c in unique):
            raise RuntimeError('Missing order identity unique constraint')


async def main():
    database = DatabaseService()
    try:
        await migrate(database)
        print('ORDER IDEMPOTENCY MIGRATION OK')
    finally:
        await database.close()


if __name__ == '__main__':
    asyncio.run(main())
