"""Stage 1 uses only synthetic rows in temporary SQLite; no remote services."""
import asyncio
import sqlite3
from contextlib import contextmanager
from pathlib import Path

import pytest
from sqlalchemy import inspect, text
from sqlalchemy.dialects.sqlite import dialect
from sqlalchemy.schema import CreateIndex, CreateTable

from models.database_models import ProductModel, InventoryModel
from models.order_models import OrderModel, OrderReceiptModel
from services.database import DatabaseService


@contextmanager
def connection(path):
    c = sqlite3.connect(path)
    try:
        with c:
            yield c
    finally:
        c.close()


def url(path):
    return "sqlite+aiosqlite:///" + path.as_posix()


def legacy(path):
    """Actual legacy ORM tables, inventory deliberately has no version column."""
    with connection(path) as c:
        for model in (ProductModel, OrderModel, OrderReceiptModel):
            c.execute(str(CreateTable(model.__table__).compile(dialect=dialect())))
            for index in model.__table__.indexes:
                c.execute(str(CreateIndex(index).compile(dialect=dialect())))
        c.execute('CREATE TABLE inventory (id INTEGER NOT NULL PRIMARY KEY, product_id VARCHAR(64) NOT NULL, stock INTEGER NOT NULL, updated_time DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL, FOREIGN KEY(product_id) REFERENCES products(product_id) ON DELETE CASCADE)')
        c.execute('CREATE UNIQUE INDEX ix_inventory_product_id ON inventory(product_id)')
        for pid, stock in (("P001", 3), ("P002", 0)):
            c.execute("INSERT INTO products(product_id,name,category,price,description,brand,seller_id,tags,image_url) VALUES (?,?,'synthetic',123.45,'','','','[]','')", (pid, "Custom " + pid))
            c.execute("INSERT INTO inventory(product_id,stock,updated_time) VALUES (?,?,'2020-01-02 03:04:05')", (pid, stock))
        c.execute("INSERT INTO orders(order_id,user_id,product_id,quantity,status,created_time) VALUES ('ORDSYNTHETIC','U001','P001',1,'SUCCESS','2020-01-02 03:04:05')")
        c.execute("INSERT INTO order_idempotency(user_id,idempotency_key,fingerprint,order_id,product_id,quantity,status,created_time) VALUES ('U001','synthetic','f','ORDSYNTHETIC','P001',1,'SUCCESS','2020-01-02 03:04:05')")
        for name in ("memory_events", "session_turns", "strategy_posteriors"):
            c.execute(f'CREATE TABLE {name} (id INTEGER PRIMARY KEY, payload TEXT)')
            c.execute(f'INSERT INTO {name} VALUES (1,?)', ("synthetic-preserved",))


def snapshot(path):
    with connection(path) as c:
        names = [r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' AND name!='inventory_outbox'")]
        result = {}
        for name in names:
            columns = [r[1] for r in c.execute(f'PRAGMA table_info("{name}")') if r[1] != "version" or name != "inventory"]
            quoted = ','.join('"' + col + '"' for col in columns)
            result[name] = c.execute(f'SELECT {quoted} FROM "{name}" ORDER BY 1').fetchall()
        return result


def migrate(path, **kwargs):
    from scripts.migrate_inventory_outbox import run_migration
    return run_migration(url(path), mode="migrate", isolated_root=path.parent,
                         confirm_isolated=True, **kwargs)


def test_new_inventory_has_server_default_zero(tmp_path):
    async def run():
        db = DatabaseService(url(tmp_path / "new.db"))
        try:
            await db.create_tables()
            async with db.engine.begin() as c:
                await c.execute(text("INSERT INTO products(product_id,name,category,price,description,brand,seller_id,tags,image_url) VALUES ('P001','Synthetic','test',1,'','','','[]','')"))
                await c.execute(text("INSERT INTO inventory(product_id,stock) VALUES ('P001',3)"))
                assert await c.scalar(text("SELECT version FROM inventory")) == 0
        finally: await db.close()
    asyncio.run(run())


def test_legacy_migration_preserves_all_business_and_adds_exact_baselines(tmp_path):
    path = tmp_path / "legacy.db"
    legacy(path)
    before = snapshot(path)
    result = migrate(path)
    assert result["state"] == "MIGRATED" and result["baseline_count"] == 2
    assert snapshot(path) == before
    with connection(path) as c:
        assert c.execute("SELECT stock,version,updated_time FROM inventory ORDER BY id").fetchall() == [(3, 0, '2020-01-02 03:04:05'), (0, 0, '2020-01-02 03:04:05')]
        assert c.execute("SELECT product_id,stock_version,stock,status FROM inventory_outbox ORDER BY product_id").fetchall() == [("P001",0,3,"PENDING"),("P002",0,0,"PENDING")]


def test_read_only_check_does_not_create_missing_database(tmp_path):
    from scripts.migrate_inventory_outbox import run_migration, MigrationSafetyError
    path = tmp_path / "missing.db"
    with pytest.raises(MigrationSafetyError, match="TARGET_NOT_FOUND"):
        run_migration(url(path))
    assert not path.exists()


def test_default_schema_cannot_install_outbox(tmp_path):
    from scripts.init_database import initialize_database
    async def run():
        assert await initialize_database(url(tmp_path / "init.db")) == (0, 0)
        db = DatabaseService(url(tmp_path / "init.db"))
        try:
            async with db.engine.connect() as c:
                names = await c.run_sync(lambda conn: inspect(conn).get_table_names())
                assert 'inventory_outbox' not in names and 'order_idempotency' not in names
        finally: await db.close()
    asyncio.run(run())


def test_repeated_migration_and_read_only_check_are_unchanged(tmp_path):
    from scripts.migrate_inventory_outbox import run_migration
    path = tmp_path / 'legacy.db'
    legacy(path)
    before_bytes = path.read_bytes()
    assert run_migration(url(path))['state'] == 'LEGACY'
    assert path.read_bytes() == before_bytes
    migrate(path)
    with connection(path) as c:
        events = c.execute('SELECT * FROM inventory_outbox ORDER BY event_id').fetchall()
    assert migrate(path)['state'] == 'COMPLETE'
    assert run_migration(url(path))['state'] == 'COMPLETE'
    with connection(path) as c:
        assert c.execute('SELECT * FROM inventory_outbox ORDER BY event_id').fetchall() == events


@pytest.mark.parametrize('value', [-1, 1.5, 'invalid'])
def test_inventory_version_constraints_on_new_and_migrated_database(tmp_path, value):
    path = tmp_path / 'legacy.db'
    legacy(path); migrate(path)
    with connection(path) as c:
        with pytest.raises(sqlite3.IntegrityError):
            c.execute('UPDATE inventory SET version=?', (value,))
    async def run():
        db = DatabaseService(url(tmp_path / 'new.db'))
        try:
            await db.create_tables()
            from sqlalchemy.exc import IntegrityError
            async with db.engine.begin() as c:
                await c.execute(text("INSERT INTO products(product_id,name,category,price,description,brand,seller_id,tags,image_url) VALUES ('P001','S','test',1,'','','','[]','')"))
                with pytest.raises(IntegrityError):
                    await c.execute(text("INSERT INTO inventory(product_id,stock,version) VALUES ('P001',3,:v)"), {'v': value})
        finally: await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('field,value', [('stock',-1), ('stock',1.5), ('stock_version',-1), ('stock_version',1.5), ('attempt_count',-1), ('attempt_count',1.5), ('status','SUCCESS'), ('status',None), ('product_id',None), ('created_at',None), ('next_retry_at',None), ('event_id',None)])
def test_outbox_database_constraints(tmp_path, field, value):
    path = tmp_path / 'legacy.db'
    legacy(path); migrate(path)
    with connection(path) as c:
        with pytest.raises(sqlite3.IntegrityError):
            c.execute('UPDATE inventory_outbox SET "' + field + '"=? WHERE product_id=?', (value, 'P001'))


@pytest.mark.parametrize('duplicate', ['event_id', 'product_version'])
def test_outbox_unique_constraints(tmp_path, duplicate):
    path = tmp_path / 'legacy.db'
    legacy(path); migrate(path)
    with connection(path) as c:
        event_id = c.execute("SELECT event_id FROM inventory_outbox WHERE product_id='P001'").fetchone()[0]
        with pytest.raises(sqlite3.IntegrityError):
            c.execute("INSERT INTO inventory_outbox(event_id,product_id,stock_version,stock,next_retry_at,created_at) VALUES (?, 'P001',?,3,0,0)", (event_id if duplicate == 'event_id' else 'another', 1 if duplicate == 'event_id' else 0))


def test_foreign_keys_enforced_on_independent_engines_and_delete_restrict(tmp_path):
    from sqlalchemy.exc import IntegrityError
    async def run():
        path = tmp_path / 'legacy.db'
        legacy(path); migrate(path)
        for _ in range(2):
            db = DatabaseService(url(path))
            try:
                async with db.engine.begin() as c:
                    assert await c.scalar(text('PRAGMA foreign_keys')) == 1
                    assert await c.scalar(text("SELECT COUNT(*) FROM inventory_outbox")) == 2
                    assert (await db.get_inventory('P001')).version == 0
                    with pytest.raises(IntegrityError):
                        await c.execute(text("INSERT INTO inventory_outbox(event_id,product_id,stock_version,stock,next_retry_at,created_at) VALUES ('bad','missing',0,0,0,0)"))
                    with pytest.raises(IntegrityError):
                        await c.execute(text("DELETE FROM inventory WHERE product_id='P002'"))
            finally: await db.close()
    asyncio.run(run())


@pytest.mark.parametrize('checkpoint', ['ALTER TABLE', 'CREATE TABLE', 'CREATE INDEX', 'INSERT INTO inventory_outbox'])
def test_real_sql_and_ddl_rollback_at_each_checkpoint(tmp_path, monkeypatch, checkpoint):
    import scripts.migrate_inventory_outbox as migration
    path = tmp_path / 'legacy.db'
    legacy(path)
    before = snapshot(path)
    execute = migration._execute
    reached = []
    def fault(c, sql, params=()):
        result = execute(c, sql, params)
        if sql.strip().startswith(checkpoint):
            reached.append(checkpoint)
            # Fail AFTER actual SQLite DDL/INSERT; this verifies rollback, not a no-op.
            c.execute('INSERT INTO deliberately_missing_fault_table VALUES (1)')
        return result
    monkeypatch.setattr(migration, '_execute', fault)
    with pytest.raises(sqlite3.OperationalError): migrate(path)
    assert reached == [checkpoint] and snapshot(path) == before
    with connection(path) as c:
        assert 'version' not in [r[1] for r in c.execute('PRAGMA table_info(inventory)')]
        assert c.execute("SELECT name FROM sqlite_master WHERE name='inventory_outbox'").fetchone() is None
    monkeypatch.setattr(migration, '_execute', execute)
    assert migrate(path)['state'] == 'MIGRATED'


@pytest.mark.parametrize('partial', ['version_only', 'outbox_only', 'bad_index', 'bad_constraint', 'missing_baseline'])
def test_partial_or_incompatible_migration_refuses_without_repair(tmp_path, partial):
    from scripts.migrate_inventory_outbox import run_migration, MigrationSafetyError
    path = tmp_path / 'legacy.db'
    legacy(path)
    if partial in {'bad_index', 'bad_constraint', 'missing_baseline'}:
        migrate(path)
    with connection(path) as c:
        if partial == 'version_only': c.execute('ALTER TABLE inventory ADD COLUMN version INTEGER NOT NULL DEFAULT 0')
        if partial == 'outbox_only': c.execute('CREATE TABLE inventory_outbox(event_id TEXT PRIMARY KEY)')
        if partial == 'bad_index': c.execute('DROP INDEX ix_outbox_due')
        if partial == 'missing_baseline': c.execute("DELETE FROM inventory_outbox WHERE product_id='P001'")
        if partial == 'bad_constraint':
            c.execute('DROP TABLE inventory_outbox')
            c.execute('CREATE TABLE inventory_outbox(event_id TEXT PRIMARY KEY)')
    before = path.read_bytes()
    for mode in ('check', 'migrate'):
        with pytest.raises(MigrationSafetyError):
            run_migration(url(path), mode=mode, isolated_root=tmp_path, confirm_isolated=True)
        assert path.read_bytes() == before


@pytest.mark.parametrize('stock', [-1, 1.5, 'bad'])
def test_illegal_legacy_stock_refuses_before_ddl(tmp_path, stock):
    from scripts.migrate_inventory_outbox import MigrationSafetyError
    path = tmp_path / 'legacy.db'
    legacy(path)
    with connection(path) as c: c.execute("UPDATE inventory SET stock=? WHERE product_id='P001'", (stock,))
    before = path.read_bytes()
    with pytest.raises(MigrationSafetyError, match='INVALID_INVENTORY_STOCK'): migrate(path)
    assert path.read_bytes() == before


@pytest.mark.parametrize('case', ['no_url', 'no_confirmation', 'no_root', 'non_sqlite', 'wrong_root'])
def test_target_and_confirmation_precede_connection(tmp_path, monkeypatch, case):
    import scripts.migrate_inventory_outbox as migration
    path = tmp_path / 'legacy.db'
    legacy(path)
    def forbidden(*a, **k): raise AssertionError('must reject before connecting')
    monkeypatch.setattr(migration, '_connect', forbidden)
    kwargs = dict(database_url=url(path), mode='migrate', isolated_root=tmp_path, confirm_isolated=True)
    if case == 'no_url': kwargs['database_url'] = None
    if case == 'no_confirmation': kwargs['confirm_isolated'] = False
    if case == 'no_root': kwargs['isolated_root'] = None
    if case == 'non_sqlite': kwargs['database_url'] = 'mysql+asyncmy://synthetic.invalid/no'
    if case == 'wrong_root': kwargs['isolated_root'] = tmp_path.parent
    with pytest.raises(migration.MigrationSafetyError): migration.run_migration(**kwargs)


def test_read_only_connection_rejects_ddl_and_no_cli_defaults(tmp_path):
    import scripts.migrate_inventory_outbox as migration
    path = tmp_path / 'legacy.db'
    legacy(path)
    c = migration._connect(path)
    try:
        with pytest.raises(sqlite3.OperationalError): c.execute('CREATE TABLE forbidden (id INTEGER)')
    finally: c.close()
    with pytest.raises(SystemExit) as exc: migration.main(['migrate'])
    assert exc.value.code == 2
    with pytest.raises(SystemExit): migration.main(['migrate', '--database-url', url(path)])


def test_query_plans_use_outbox_composite_indexes(tmp_path):
    path = tmp_path / 'legacy.db'
    legacy(path); migrate(path)
    with connection(path) as c:
        due = str(c.execute("EXPLAIN QUERY PLAN SELECT event_id FROM inventory_outbox WHERE status='PENDING' AND next_retry_at<=0 ORDER BY next_retry_at,created_at,event_id LIMIT 10").fetchall())
        lease = str(c.execute("EXPLAIN QUERY PLAN SELECT event_id FROM inventory_outbox WHERE status='LEASED' AND lease_until<0 LIMIT 10").fetchall())
        assert 'ix_outbox_due' in due and 'ix_outbox_lease' in lease


def test_metadata_create_all_cannot_upgrade_old_inventory(tmp_path):
    async def run():
        path = tmp_path / 'legacy.db'
        legacy(path)
        db = DatabaseService(url(path))
        try:
            await db.create_tables()
            async with db.engine.connect() as c:
                cols = await c.run_sync(lambda conn: inspect(conn).get_columns('inventory'))
                assert 'version' not in {col['name'] for col in cols}
        finally: await db.close()
    asyncio.run(run())


def test_actual_memory_session_and_posterior_tables_preserved(tmp_path):
    from services.memory_store import MemoryStore
    async def run():
        path = tmp_path / 'legacy.db'
        legacy(path)
        with connection(path) as c:
            for name in ('memory_events', 'session_turns', 'strategy_posteriors'):
                c.execute('DROP TABLE ' + name)
        memory = MemoryStore(url(path))
        try:
            await memory.initialize()
            async with memory.engine.begin() as c:
                await c.execute(text("INSERT INTO memory_events VALUES ('synthetic-event','U001','preference','{}',123)"))
                await c.execute(text("INSERT INTO session_turns(user_id,session_id,payload,created) VALUES ('U001','synthetic-session','{}',123)"))
                await c.execute(text('UPDATE strategy_posteriors SET alpha=17,beta=9'))
            before = snapshot(path)
            migrate(path)
            assert snapshot(path) == before
        finally:
            await memory.close()
    asyncio.run(run())


def test_preexisting_corrupt_outbox_data_is_not_complete(tmp_path):
    from scripts.migrate_inventory_outbox import MigrationSafetyError
    path = tmp_path / 'legacy.db'
    legacy(path); migrate(path)
    with connection(path) as c:
        # Emulate offline corruption/legacy writer deliberately bypassing CHECK.
        c.execute('PRAGMA ignore_check_constraints=ON')
        c.execute("UPDATE inventory_outbox SET stock=-1 WHERE product_id='P001'")
    before = path.read_bytes()
    with pytest.raises(MigrationSafetyError, match='INVALID_OUTBOX_DATA'):
        migrate(path)
    assert path.read_bytes() == before
