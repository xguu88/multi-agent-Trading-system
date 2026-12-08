"""Future explicit write port only. No concrete DB writer or auto-save exists."""
from typing import Protocol
from .memory_guard import MemoryGuardResult
from .models import MemoryRecord


class MemoryWriter(Protocol):
    async def write(self, reviewed: MemoryGuardResult) -> MemoryRecord:
        """Must recheck review/ownership/expiry/idempotency; never accept raw proposals.

        Future implementations need independent authorization; a dataclass review
        is not a cryptographic capability or a public write permission.
        """
        ...
