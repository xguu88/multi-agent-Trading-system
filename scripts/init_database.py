"""Schema-only by default; demo seed requires explicit isolation confirmation."""

from __future__ import annotations

import asyncio
import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, PROJECT_ROOT)

from services.database import DatabaseService
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError


async def initialize_database(database_url: str | None = None, *, seed_demo: bool = False,
                              confirm_isolated_demo: bool = False) -> tuple[int, int]:
    if seed_demo and (not database_url or confirm_isolated_demo is not True):
        raise ValueError("DEMO_SEED_EXPLICIT_TARGET_AND_CONFIRMATION_REQUIRED")
    if seed_demo:
        try:
            driver = make_url(database_url).drivername
        except ArgumentError:
            raise ValueError("DEMO_SEED_INVALID_DATABASE_URL") from None
        if driver != "sqlite+aiosqlite":
            raise ValueError("DEMO_SEED_SQLITE_ONLY")
    service = DatabaseService(database_url)
    try:
        await service.create_tables(include_order_idempotency=False)
        if seed_demo:
            from agents.product_rec_agent import MOCK_PRODUCTS
            return await service.seed_products(MOCK_PRODUCTS, allow_demo_seed=True)
        return 0, 0
    finally:
        await service.close()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", nargs="?", choices=("schema", "seed-demo"), default="schema")
    parser.add_argument("--database-url", help="Explicit operator-selected target; never printed")
    parser.add_argument("--confirm-isolated-demo", action="store_true",
                        help="Confirm the target is an authorized isolated demo database")
    args = parser.parse_args(argv)
    if args.operation == "seed-demo" and (not args.database_url or not args.confirm_isolated_demo):
        parser.error("seed-demo requires --database-url and --confirm-isolated-demo")
    product_count, inventory_count = asyncio.run(initialize_database(
        args.database_url, seed_demo=args.operation == "seed-demo",
        confirm_isolated_demo=args.confirm_isolated_demo))
    print("Database schema ready; no existing business rows modified")
    print(f"products_added={product_count}, inventory_added={inventory_count}")


if __name__ == "__main__":
    main()
