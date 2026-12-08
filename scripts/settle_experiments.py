"""Idempotent attribution-window settlement; safe to run repeatedly by operator."""
import asyncio
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from services.memory_store import MemoryStore


async def main():
    store = MemoryStore()
    try:
        print("settled_count=", await store.settle())
    finally:
        await store.close()


if __name__ == "__main__":
    asyncio.run(main())
