"""Injected vector retrieval interface only. No embedding/network client."""
from abc import ABC, abstractmethod
from copy import deepcopy
from models.retrieval_candidate import RetrievalHit
from services.bm25_retriever import validate_documents


class VectorRetrievalError(RuntimeError):
    """Implementations normalize known backend failures to this type."""


class VectorRetriever(ABC):
    @abstractmethod
    def retrieve(self, query: str, product_documents, *, top_k: int) -> list[RetrievalHit]:
        """Return IDs/scores within supplied constrained documents, not facts."""


class FakeVectorRetriever(VectorRetriever):
    """Fixed synthetic hits; deliberately no inferred or computed embedding.

    Supplied hits may be malicious/foreign to exercise the caller boundary.
    Normal fake usage returns []; this is NOT semantic retrieval evidence.
    """
    def __init__(self, hits=(), *, error=None):
        self.hits = [RetrievalHit.model_validate(h.model_dump()) for h in hits]
        self.error, self.call_count = error, 0
        self.seen_ids = []

    def retrieve(self, query, product_documents, *, top_k=100):
        self.call_count += 1
        self.seen_ids = [p.id for p in validate_documents(product_documents)]
        if self.error is not None:
            raise self.error
        return deepcopy(self.hits[:top_k])
