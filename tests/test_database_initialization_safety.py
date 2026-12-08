"""Initialization regressions use synthetic rows and temporary SQLite only."""
import asyncio
from types import SimpleNamespace

import pytest
from sqlalchemy import text, select
from models.database_models import ProductModel, InventoryModel
from models.order_models import OrderModel, OrderReceiptModel
from models.schemas import Product
from services.database import DatabaseService
from services.memory_store import MemoryStore
import scripts.init_database as initializer


def url(tmp_path):
    return 'sqlite+aiosqlite:///' + str(tmp_path / 'isolated.db')


async def existing(db):
    await db.create_tables()
    async with db.session_factory() as session:
        session.add_all([ProductModel(product_id='P001', name='Actual One', category='test', price=123.45),
                         ProductModel(product_id='P002', name='Actual Two', category='test', price=67.89)])
        await session.flush()
        session.add_all([InventoryModel(product_id='P001', stock=3), InventoryModel(product_id='P002', stock=0),
            OrderModel(order_id='ORDSYNTHETIC', user_id='U001', product_id='P001', quantity=1, status='SUCCESS'),
            OrderReceiptModel(user_id='U001', idempotency_key='synthetic', fingerprint='f' * 64,
                order_id='ORDSYNTHETIC', product_id='P001', quantity=1, status='SUCCESS')])
        await session.commit()


async def snapshot(db):
    async with db.engine.connect() as connection:
        return {name: [tuple(row) for row in (await connection.execute(text('SELECT * FROM ' + name + ' ORDER BY 1'))).all()]
                for name in ('products', 'inventory', 'orders', 'order_idempotency')}


def test_default_initialization_preserves_existing_business(monkeypatch, tmp_path):
    async def run():
        db = DatabaseService(url(tmp_path))
        try:
            await existing(db)
            before = await snapshot(db)
            monkeypatch.setattr(initializer, 'DatabaseService', lambda *a, **k: db)
            await initializer.initialize_database()
            assert await snapshot(db) == before
        finally: await db.close()
    asyncio.run(run())


def test_empty_default_initialization_does_not_seed(monkeypatch, tmp_path):
    async def run():
        db = DatabaseService(url(tmp_path))
        try:
            monkeypatch.setattr(initializer, 'DatabaseService', lambda *a, **k: db)
            assert await initializer.initialize_database() == (0, 0)
            assert await db.get_all_products() == []
        finally: await db.close()
    asyncio.run(run())


def test_low_level_seed_requires_explicit_authorization(tmp_path):
    async def run():
        db = DatabaseService(url(tmp_path))
        try:
            await db.create_tables()
            with pytest.raises(ValueError, match='DEMO_SEED_AUTHORIZATION_REQUIRED'):
                await db.seed_products([Product(product_id='P001', name='Demo', category='test', price=1, stock=500)])
            assert await db.get_all_products() == []
        finally: await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('record', ['product', 'inventory', 'order', 'receipt', 'memory', 'posterior', 'other'])
def test_any_existing_business_record_blocks_authorized_seed(tmp_path, record):
    async def run():
        db = DatabaseService(url(tmp_path))
        try:
            await db.create_tables()
            async with db.engine.begin() as conn:
                if record in {'inventory', 'order'}:
                    # Test-only emulation of a legacy FK-disabled writer, before
                    # its first DML. Normal DatabaseService connections enforce FK.
                    await conn.execute(text('PRAGMA foreign_keys=OFF'))
                if record in {'memory', 'posterior', 'other'}:
                    name = {'memory': 'memory_events', 'posterior': 'strategy_posteriors', 'other': 'custom_business'}[record]
                    await conn.execute(text('CREATE TABLE ' + name + ' (value INTEGER)'))
                    await conn.execute(text('INSERT INTO ' + name + ' VALUES (7)'))
                elif record == 'product':
                    await conn.execute(text("INSERT INTO products (product_id,name,category,price,description,brand,seller_id,tags,image_url) VALUES ('P001','Actual','test',123,'','','','[]','')"))
                elif record == 'inventory':
                    # Orphan legacy rows must also block seed, even without FK enforcement.
                    await conn.execute(text("INSERT INTO inventory (product_id,stock) VALUES ('P001',0)"))
                elif record == 'order':
                    await conn.execute(text("INSERT INTO orders (order_id,user_id,product_id,quantity,status) VALUES ('LEGACY','U001','P001',1,'SUCCESS')"))
                else:
                    await conn.execute(text("INSERT INTO order_idempotency (user_id,idempotency_key,fingerprint,order_id,product_id,quantity,status) VALUES ('U001','old','f','ORDOLD','P001',1,'SUCCESS')"))
            async with db.engine.connect() as conn:
                await conn.execute(text('PRAGMA foreign_keys=ON'))
            before = await snapshot(db)
            with pytest.raises(ValueError, match='DEMO_SEED_DATABASE_NOT_EMPTY'):
                await db.seed_products([Product(product_id='P001', name='Demo', category='test', price=1, stock=500)], allow_demo_seed=True)
            assert await snapshot(db) == before
        finally: await db.close()
    asyncio.run(run())


def test_repeated_schema_preserves_memory_and_posterior(monkeypatch, tmp_path):
    async def run():
        db = DatabaseService(url(tmp_path))
        memory = MemoryStore(url(tmp_path))
        try:
            await existing(db)
            await memory.initialize()
            async with db.engine.begin() as conn:
                await conn.execute(text("INSERT INTO memory_events VALUES ('e','U001','preference','{}',123)"))
                await conn.execute(text("UPDATE strategy_posteriors SET alpha=17,beta=9"))
                await conn.execute(text("INSERT INTO session_turns (user_id,session_id,payload,created) VALUES ('U001','s','{}',123)"))
            async def memory_rows():
                async with db.engine.connect() as conn:
                    return {name: [tuple(row) for row in (await conn.execute(text('SELECT * FROM ' + name + ' ORDER BY 1'))).all()]
                            for name in ('memory_events', 'session_turns', 'strategy_posteriors')}
            before, history = await snapshot(db), await memory_rows()
            monkeypatch.setattr(initializer, 'DatabaseService', lambda *a, **k: db)
            for _ in range(2): await initializer.initialize_database()
            assert await snapshot(db) == before and await memory_rows() == history
            memory.ready = False
            await memory.initialize()
            assert await memory_rows() == history and await snapshot(db) == before
        finally:
            await memory.close()
            await db.close()
    asyncio.run(run())


def test_schema_excludes_dedicated_order_migration(monkeypatch, tmp_path):
    from sqlalchemy import inspect
    async def run():
        db = DatabaseService(url(tmp_path))
        try:
            monkeypatch.setattr(initializer, 'DatabaseService', lambda *a, **k: db)
            await initializer.initialize_database()
            async with db.engine.connect() as conn:
                names = await conn.run_sync(lambda c: inspect(c).get_table_names())
            assert {'products', 'inventory', 'orders'} <= set(names)
            assert 'order_idempotency' not in names
        finally: await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('target,confirm', [(None, False), (None, True), ('sqlite+aiosqlite:///:memory:', False)])
def test_demo_requires_explicit_target_and_isolation_confirmation(monkeypatch, target, confirm):
    def forbidden(*a, **k):
        pytest.fail('must reject before constructing a connection')
    monkeypatch.setattr(initializer, 'DatabaseService', forbidden)
    with pytest.raises(ValueError, match='DEMO_SEED_EXPLICIT_TARGET_AND_CONFIRMATION_REQUIRED'):
        asyncio.run(initializer.initialize_database(target, seed_demo=True, confirm_isolated_demo=confirm))


def test_explicit_new_demo_can_be_created_but_not_reseeded(tmp_path):
    from agents.product_rec_agent import MOCK_PRODUCTS
    async def run():
        assert await initializer.initialize_database(url(tmp_path), seed_demo=True, confirm_isolated_demo=True) == (len(MOCK_PRODUCTS), len(MOCK_PRODUCTS))
        db = DatabaseService(url(tmp_path))
        try:
            before = await db.get_all_inventory()
            assert len(before) == len(MOCK_PRODUCTS)
            with pytest.raises(ValueError, match='DEMO_SEED_DATABASE_NOT_EMPTY'):
                await initializer.initialize_database(url(tmp_path), seed_demo=True, confirm_isolated_demo=True)
            assert [(x.product_id,x.stock) for x in await db.get_all_inventory()] == [(x.product_id,x.stock) for x in before]
        finally: await db.close()
    asyncio.run(run())


def test_connection_failure_does_not_seed_or_fallback(monkeypatch):
    calls = []
    class Failed:
        async def create_tables(self, **kwargs):
            calls.append('schema')
            raise ConnectionError('synthetic offline failure')
        async def seed_products(self, *args, **kwargs): calls.append('seed')
        async def close(self): calls.append('close')
    monkeypatch.setattr(initializer, 'DatabaseService', lambda *a, **k: Failed())
    with pytest.raises(ConnectionError):
        asyncio.run(initializer.initialize_database('sqlite+aiosqlite:///:memory:', seed_demo=True, confirm_isolated_demo=True))
    assert calls == ['schema', 'close']


def test_mid_insert_error_rolls_back_every_row(tmp_path):
    from sqlalchemy import event
    async def run():
        db = DatabaseService(url(tmp_path))
        attempts = []
        def inject(conn, cursor, statement, parameters, context, executemany):
            if statement.upper().startswith('INSERT INTO PRODUCTS'):
                attempts.append(1)
                if len(attempts) == 2: raise RuntimeError('synthetic second insert failure')
        try:
            await db.create_tables()
            event.listen(db.engine.sync_engine, 'before_cursor_execute', inject)
            products = [Product(product_id=f'P00{i}', name='Demo', category='test', price=1, stock=5) for i in (1,2)]
            with pytest.raises(RuntimeError):
                await db.seed_products(products, allow_demo_seed=True)
            assert len(attempts) == 2
            assert await db.get_all_products() == [] and await db.get_all_inventory() == []
        finally:
            event.remove(db.engine.sync_engine, 'before_cursor_execute', inject)
            await db.close()
    asyncio.run(run())


def test_concurrent_seed_only_one_writer_succeeds(tmp_path):
    async def run():
        a, b = DatabaseService(url(tmp_path)), DatabaseService(url(tmp_path))
        try:
            await a.create_tables()
            products = [Product(product_id='P001', name='Demo', category='test', price=1, stock=5)]
            results = await asyncio.gather(a.seed_products(products, allow_demo_seed=True), b.seed_products(products, allow_demo_seed=True), return_exceptions=True)
            assert sum(isinstance(r, tuple) for r in results) == 1
            assert sum(isinstance(r, ValueError) and str(r) == 'DEMO_SEED_DATABASE_NOT_EMPTY' for r in results) == 1
            assert (await a.get_inventory('P001')).stock == 5
        finally:
            await a.close()
            await b.close()
    asyncio.run(run())


def test_specific_memory_and_receipt_scripts_preserve_business(monkeypatch, tmp_path):
    import scripts.init_memory as memory_script
    from scripts.migrate_order_idempotency import migrate
    async def run():
        db = DatabaseService(url(tmp_path))
        memory = MemoryStore(url(tmp_path))
        try:
            await existing(db)
            before = await snapshot(db)
            monkeypatch.setattr(memory_script, 'MemoryStore', lambda: memory)
            await memory_script.main()
            await migrate(db)
            await migrate(db)
            assert await snapshot(db) == before
        finally:
            await memory.close()
            await db.close()
    asyncio.run(run())


def test_startup_and_import_have_no_seed_entry():
    import ast
    from pathlib import Path
    tree = ast.parse(Path('main.py').read_text(encoding='utf-8-sig'))
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert 'seed_products' not in names and 'initialize_database' not in names
    assert any(isinstance(n, ast.If) and isinstance(n.test, ast.Compare) for n in ast.walk(ast.parse(Path('scripts/init_database.py').read_text(encoding='utf-8-sig'))))


def test_cli_defaults_to_schema_and_never_prints_target(tmp_path, capsys):
    target = 'sqlite+aiosqlite:///' + str(tmp_path / 'TARGET_SENTINEL.db')
    initializer.main(['--database-url', target])
    assert 'products_added=0, inventory_added=0' in capsys.readouterr().out
    initializer.main(['schema', '--database-url', target])
    assert 'TARGET_SENTINEL' not in capsys.readouterr().out


def test_cli_demo_without_confirmation_is_rejected(tmp_path):
    with pytest.raises(SystemExit) as exc:
        initializer.main(['seed-demo', '--database-url', url(tmp_path)])
    assert exc.value.code == 2 and not (tmp_path / 'isolated.db').exists()


def test_unsupported_demo_target_rejected_before_connecting(monkeypatch):
    monkeypatch.setattr(initializer, 'DatabaseService', lambda *a, **k: pytest.fail('no non-SQLite DDL allowed'))
    with pytest.raises(ValueError, match='DEMO_SEED_SQLITE_ONLY'):
        asyncio.run(initializer.initialize_database('mysql+asyncmy://synthetic@localhost/demo', seed_demo=True, confirm_isolated_demo=True))


def test_actual_lifespan_only_syncs_existing_inventory(monkeypatch, tmp_path):
    import main
    from services.inventory_sync import InventorySyncService
    class Redis:
        def __init__(self): self.values = {}
        def pipeline(self):
            parent = self
            class Pipe:
                def set(self, key, value): parent.values[key] = value
                async def execute(self): return [True] * len(parent.values)
            return Pipe()
        async def aclose(self): pass
    async def noop(): pass
    async def ready(): return True
    async def run():
        db = DatabaseService(url(tmp_path))
        fake = Redis()
        try:
            await existing(db)
            before = await snapshot(db)
            def reject_seed(*a, **k): pytest.fail('lifespan must never seed')
            monkeypatch.setattr(DatabaseService, 'seed_products', reject_seed)
            monkeypatch.setattr(main, 'build_recommendation_graph', lambda: object())
            monkeypatch.setattr(main, 'InventorySyncService', lambda **k: InventorySyncService(redis_client=fake, database_service=db))
            monkeypatch.setattr(main, 'get_shared_mcp_client', lambda: SimpleNamespace(start=ready))
            monkeypatch.setattr(main, 'close_shared_mcp_client', noop)
            monkeypatch.setattr(main, 'close_recommendation_memory', noop)
            monkeypatch.setattr(main, 'rec_graph', None)
            async with main.lifespan(main.app):
                assert fake.values == {'inventory:P001': 3, 'inventory:P002': 0}
            assert await snapshot(db) == before
        finally: await db.close()
    asyncio.run(run())
