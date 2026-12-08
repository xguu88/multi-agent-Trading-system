"""Stage 1 isolated-only migration. Explicit URL; check is truly read-only.

Writes are restricted to existing .test_runs/isolated-* directories (or a
outbox-isolated-* directory immediately inside the OS temp directory). This
entry is deliberately not a production migration tool.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sqlalchemy.dialects.sqlite import dialect
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError
from sqlalchemy.schema import CreateIndex, CreateTable
from models.database_models import InventoryModel, ProductModel
from models.order_models import OrderModel, OrderReceiptModel
from models.inventory_outbox import InventoryOutboxModel


class MigrationSafetyError(ValueError):
    """Machine codes only: do not include URL, rows, SQL errors or identities."""


def _target(database_url):
    if not database_url:
        raise MigrationSafetyError("EXPLICIT_TARGET_REQUIRED")
    try:
        parsed = make_url(database_url)
    except (ArgumentError, TypeError):
        raise MigrationSafetyError("INVALID_TARGET_URL") from None
    if parsed.drivername != "sqlite+aiosqlite" or parsed.query or parsed.host or parsed.username or parsed.password:
        raise MigrationSafetyError("FILE_SQLITE_TARGET_REQUIRED")
    path = Path(parsed.database or "")
    if not path.is_absolute() or not path.is_file() or path.is_symlink():
        raise MigrationSafetyError("TARGET_NOT_FOUND")
    return path.resolve()


def _authorize(path, isolated_root, confirm_isolated):
    if confirm_isolated is not True or isolated_root is None:
        raise MigrationSafetyError("ISOLATED_CONFIRMATION_REQUIRED")
    root = Path(isolated_root)
    if not root.is_absolute() or not root.is_dir() or root.is_symlink():
        raise MigrationSafetyError("ISOLATED_ROOT_REQUIRED")
    root = root.resolve()
    workspace_tests = Path(__file__).resolve().parents[1] / ".test_runs"
    allowed = ((root.parent == workspace_tests.resolve() and root.name.startswith("isolated-")) or
               (root.parent == Path(tempfile.gettempdir()).resolve() and root.name.startswith("outbox-isolated-")))
    if not allowed or path.parent != root:
        raise MigrationSafetyError("TARGET_OUTSIDE_ISOLATED_ROOT")


def _connect(path, writable=False):
    c = sqlite3.connect(path.as_uri() + ("?mode=rw" if writable else "?mode=ro"), uri=True, isolation_level=None)
    c.execute("PRAGMA foreign_keys=ON")
    if c.execute("PRAGMA foreign_keys").fetchone() != (1,):
        c.close()
        raise MigrationSafetyError("FOREIGN_KEYS_UNAVAILABLE")
    if not writable:
        c.execute("PRAGMA query_only=ON")
    return c


def _quote(name):
    return '"' + name.replace('"', '""') + '"'


def _reference():
    c = sqlite3.connect(":memory:", isolation_level=None)
    for model in (ProductModel, InventoryModel, OrderModel, OrderReceiptModel, InventoryOutboxModel):
        c.execute(str(CreateTable(model.__table__).compile(dialect=dialect())))
        for index in model.__table__.indexes:
            c.execute(str(CreateIndex(index).compile(dialect=dialect())))
    return c


def _columns(c, name):
    result = {}
    for row in c.execute("PRAGMA table_info(" + _quote(name) + ")"):
        declared_type, required, default, primary = row[2:]
        # SQLAlchemy renders server_default="0" as '0'; ALTER uses numeric 0.
        # SQLite INTEGER affinity gives both the same stored integer default.
        if declared_type == "INTEGER" and default == "'0'":
            default = "0"
        result[row[1]] = (declared_type, required, default, primary)
    return result


def _unique(c, name):
    return {tuple(r[2] for r in c.execute("PRAGMA index_info(" + _quote(index[1]) + ")"))
            for index in c.execute("PRAGMA index_list(" + _quote(name) + ")") if index[2] and not index[4]}


def _foreign(c, name):
    return {tuple(row[2:8]) for row in c.execute("PRAGMA foreign_key_list(" + _quote(name) + ")")}


def _normalized(sql):
    return ''.join(sql.lower().split()).replace('"', '').replace('`', '')


def _validate(c, *, require_baselines=True):
    names = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    has_version = "version" in _columns(c, "inventory")
    has_outbox = "inventory_outbox" in names
    if has_version != has_outbox:
        raise MigrationSafetyError("PARTIAL_MIGRATION")
    ref = _reference()
    try:
        for model in (ProductModel, InventoryModel, OrderModel, OrderReceiptModel):
            name = model.__tablename__
            expected = _columns(ref, name)
            if name == "inventory" and not has_version:
                expected.pop("version")
            if _columns(c, name) != expected or not _unique(ref, name) <= _unique(c, name) or _foreign(c, name) != _foreign(ref, name):
                raise MigrationSafetyError("UNEXPECTED_BUSINESS_SCHEMA")
        if c.execute("SELECT 1 FROM inventory WHERE typeof(stock)!='integer' OR stock<0 LIMIT 1").fetchone():
            raise MigrationSafetyError("INVALID_INVENTORY_STOCK")
        if c.execute("PRAGMA foreign_key_check").fetchone():
            raise MigrationSafetyError("FOREIGN_KEY_VIOLATION")
        if has_version:
            inv_sql = c.execute("SELECT sql FROM sqlite_master WHERE name='inventory'").fetchone()[0]
            if "typeof(version)='integer'andversion>=0" not in _normalized(inv_sql):
                raise MigrationSafetyError("UNEXPECTED_VERSION_CONSTRAINT")
            if c.execute("SELECT 1 FROM inventory WHERE typeof(version)!='integer' OR version<0 LIMIT 1").fetchone():
                raise MigrationSafetyError("INVALID_INVENTORY_VERSION")
            name = "inventory_outbox"
            if _columns(c, name) != _columns(ref, name) or _unique(c, name) != _unique(ref, name) or _foreign(c, name) != _foreign(ref, name):
                raise MigrationSafetyError("UNEXPECTED_OUTBOX_SCHEMA")
            actual = _normalized(c.execute("SELECT sql FROM sqlite_master WHERE name=?", (name,)).fetchone()[0])
            for constraint in InventoryOutboxModel.__table__.constraints:
                if hasattr(constraint, "sqltext") and 'check(' + _normalized(str(constraint.sqltext)) + ')' not in actual:
                    raise MigrationSafetyError("UNEXPECTED_OUTBOX_CONSTRAINT")
            for index in InventoryOutboxModel.__table__.indexes:
                row = c.execute("SELECT tbl_name FROM sqlite_master WHERE type='index' AND name=?", (index.name,)).fetchone()
                cols = tuple(r[2] for r in c.execute("PRAGMA index_info(" + _quote(index.name) + ")"))
                if row != (name,) or cols != tuple(col.name for col in index.columns):
                    raise MigrationSafetyError("UNEXPECTED_OUTBOX_INDEX")
            if c.execute("SELECT 1 FROM inventory_outbox WHERE typeof(stock)!='integer' OR stock<0 OR typeof(stock_version)!='integer' OR stock_version<0 OR typeof(attempt_count)!='integer' OR attempt_count<0 OR status NOT IN ('PENDING','LEASED','DELIVERED','DEAD') LIMIT 1").fetchone():
                raise MigrationSafetyError("INVALID_OUTBOX_DATA")
            if require_baselines and c.execute("SELECT 1 FROM inventory i LEFT JOIN inventory_outbox o ON i.product_id=o.product_id AND o.stock_version=0 WHERE o.event_id IS NULL LIMIT 1").fetchone():
                raise MigrationSafetyError("INCOMPLETE_BASELINES")
        return "COMPLETE" if has_version else "LEGACY"
    finally:
        ref.close()


def _snapshot(c):
    """Streaming hashes of ALL pre-existing business rows, never log payloads."""
    result = {}
    for (name,) in c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' AND name!='inventory_outbox'").fetchall():
        cols = [col for col in _columns(c, name) if name != 'inventory' or col != 'version']
        fields = ','.join(_quote(col) for col in cols)
        digest = hashlib.sha256()
        count = 0
        for row in c.execute('SELECT ' + fields + ' FROM ' + _quote(name) + ' ORDER BY ' + fields):
            digest.update(repr(row).encode('utf-8')); digest.update(b'\n')
            count += 1
        result[name] = (tuple(cols), count, digest.hexdigest())
    return result


def _execute(c, sql, params=()):
    """Fault injection boundary; no business network or error swallowing."""
    return c.execute(sql, params)


def run_migration(database_url=None, *, mode="check", isolated_root=None, confirm_isolated=False):
    if mode not in {"check", "migrate"}:
        raise MigrationSafetyError("INVALID_MIGRATION_MODE")
    path = _target(database_url)
    if mode == "migrate":
        _authorize(path, isolated_root, confirm_isolated)
    c = _connect(path, writable=mode == "migrate")
    try:
        # Explicit sqlite3 BEGIN, not SQLAlchemy's driver-dependent implicit BEGIN.
        c.execute("BEGIN IMMEDIATE" if mode == "migrate" else "BEGIN")
        state = _validate(c)
        before = _snapshot(c)
        if state == "LEGACY" and mode == "migrate":
            _execute(c, "ALTER TABLE inventory ADD COLUMN version INTEGER NOT NULL DEFAULT 0 CONSTRAINT ck_inventory_version CHECK(typeof(version) = 'integer' AND version >= 0)")
            _execute(c, str(CreateTable(InventoryOutboxModel.__table__).compile(dialect=dialect())))
            for index in sorted(InventoryOutboxModel.__table__.indexes, key=lambda i: i.name):
                _execute(c, str(CreateIndex(index).compile(dialect=dialect())))
            now = time.time_ns() // 1_000_000
            rows = c.execute("SELECT product_id,stock FROM inventory ORDER BY id")
            while batch := rows.fetchmany(100):
                for pid, stock in batch:
                    _execute(c, "INSERT INTO inventory_outbox(event_id,product_id,stock_version,stock,status,attempt_count,next_retry_at,created_at) VALUES (?,?,0,?,'PENDING',0,?,?)", (uuid.uuid4().hex, pid, stock, now, now))
            if _validate(c) != "COMPLETE" or _snapshot(c) != before:
                raise MigrationSafetyError("MIGRATION_VERIFICATION_FAILED")
            # Baselines must be exact, not made from MOCK or previous orders.
            if c.execute("SELECT 1 FROM inventory i LEFT JOIN inventory_outbox o ON i.product_id=o.product_id AND o.stock_version=0 WHERE o.event_id IS NULL OR o.stock!=i.stock LIMIT 1").fetchone():
                raise MigrationSafetyError("BASELINE_VERIFICATION_FAILED")
            state = "MIGRATED"
        count = c.execute("SELECT COUNT(*) FROM inventory_outbox WHERE stock_version=0").fetchone()[0] if state != 'LEGACY' else 0
        c.execute("COMMIT")
        return {"state": state, "baseline_count": count, "sqlite_version": sqlite3.sqlite_version,
                "foreign_keys": True}
    finally:
        # Exception or cancellation at any DDL/INSERT checkpoint rolls back.
        if c.in_transaction:
            c.execute("ROLLBACK")
        c.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "migrate"))
    parser.add_argument("--database-url", required=True)
    parser.add_argument("--isolated-root")
    parser.add_argument("--confirm-isolated", action="store_true")
    args = parser.parse_args(argv)
    if args.mode == 'migrate' and (not args.isolated_root or not args.confirm_isolated):
        parser.error("migrate requires --isolated-root and --confirm-isolated")
    result = run_migration(args.database_url, mode=args.mode, isolated_root=args.isolated_root,
                           confirm_isolated=args.confirm_isolated)
    print(result)  # Fixed status/count/version only; never URL or business data.


if __name__ == "__main__":
    main()
