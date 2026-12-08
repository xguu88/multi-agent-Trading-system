"""Idempotent index build, reading repository plus existing local candidates."""
#构建向量索引数据库chroma，向初始化之后的chroma传入products
import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents.product_rec_agent import MOCK_PRODUCTS, SEMANTIC_CANDIDATES
from services.database import DatabaseService
from services.product_repository import ProductRepository
from services.product_vector_service import ProductVectorService


async def catalog():
    db = DatabaseService()
    try:
        products = await ProductRepository(db, MOCK_PRODUCTS).get_products()
        indexed = {p.product_id: p for p in products}
        for product in SEMANTIC_CANDIDATES:
            indexed.setdefault(product.product_id, product)
        return list(indexed.values())
    finally:
        await db.close()


async def main(rebuild=False):
    started = time.perf_counter()
    service = ProductVectorService()
    products = await catalog()
    count = await (service.rebuild_index(products) if rebuild else service.build_index(products))
    print(json.dumps({"count": count, "build_ms": (time.perf_counter()-started)*1000,
                      "source": "repository + existing local P016-P018 candidates"}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rebuild', action='store_true')
    asyncio.run(main(parser.parse_args().rebuild))
