"""Add memory/experiment tables only: does not reseed or alter business rows."""
import asyncio
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from services.memory_store import MemoryStore


async def main():
    store = MemoryStore()
    try:
        await store.initialize()
        print("MEMORY TABLES READY (additive migration)")
    finally:
        await store.close()


if __name__ == "__main__":
    asyncio.run(main())
