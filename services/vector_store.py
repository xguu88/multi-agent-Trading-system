"""Isolated Chroma store. No query text/documents/user data are persisted."""
from abc import ABC, abstractmethod
import json
from math import isfinite
from uuid import uuid4
from models.embedding_record import EmbeddingRecord, VectorMatch
from models.retrieval_candidate import RetrievalError
from services.embedding_service import validate_vector


class VectorStore(ABC):
    @abstractmethod
    def add(self, records): ...

    @abstractmethod
    def search(self, vector, *, allowed_ids, top_k): ...

    @abstractmethod
    def delete(self, product_ids): ...


class ChromaVectorStore(VectorStore):
    def __init__(self, *, model_id, dimension, collection=None, collection_name=None):
        if type(dimension) is not int or not 1 <= dimension <= 4096 or not isinstance(model_id, str) or not model_id:
            raise RetrievalError('VECTOR_STORE_CONFIG_INVALID')
        self.model_id, self.dimension = model_id, dimension
        self.client = None
        if collection is None:
            try:
                import chromadb
                from chromadb.config import Settings
                self.client = chromadb.EphemeralClient(Settings(anonymized_telemetry=False))
                collection = self.client.create_collection(collection_name or 'step8_' + uuid4().hex,
                    embedding_function=None, metadata={'hnsw:space': 'cosine',
                        'model_id': model_id, 'dimension': dimension})
            except (ImportError, OSError, ValueError, RuntimeError) as exc:
                raise RetrievalError('RETRIEVAL_VECTOR_STORE_FAILED') from exc
        self.collection = collection
        metadata = collection.metadata or {}
        if metadata.get('model_id') != model_id or metadata.get('dimension') != dimension or metadata.get('hnsw:space') != 'cosine':
            raise RetrievalError('VECTOR_STORE_SPACE_MISMATCH')

    def _call(self, name, **kwargs):
        from chromadb.errors import ChromaError
        try:
            return getattr(self.collection, name)(**kwargs)
        except (ChromaError, OSError, ValueError, RuntimeError) as exc:
            raise RetrievalError('RETRIEVAL_VECTOR_STORE_FAILED') from exc

    def add(self, records):
        if not isinstance(records, list) or len(records) > 2000:
            raise RetrievalError('VECTOR_STORE_INPUT_INVALID')
        values = [EmbeddingRecord.model_validate(r.model_dump()) for r in records]
        if len({r.product_id for r in values}) != len(values):
            raise RetrievalError('VECTOR_STORE_DUPLICATE_ID')
        if any(r.model_id != self.model_id for r in values):
            raise RetrievalError('VECTOR_STORE_SPACE_MISMATCH')
        vectors = [validate_vector(r.embedding, dimension=self.dimension) for r in values]
        if values:
            self._call('upsert', ids=[r.product_id for r in values], embeddings=vectors,
                metadatas=[{'product_id': r.product_id, 'model_id': r.model_id,
                    'content_hash': r.content_hash,
                    'product_metadata': json.dumps(r.metadata.model_dump(mode='json'), ensure_ascii=False)} for r in values])

    def search(self, vector, *, allowed_ids, top_k):
        if (not isinstance(allowed_ids, list) or len(allowed_ids) > 2000 or
                len(set(allowed_ids)) != len(allowed_ids) or any(type(i) is not str or not i for i in allowed_ids)
                or type(top_k) is not int or not 1 <= top_k <= 2000):
            raise RetrievalError('VECTOR_STORE_INPUT_INVALID')
        vector = validate_vector(vector, dimension=self.dimension)
        if not allowed_ids:
            return []
        # Filter INSIDE Chroma BEFORE topK; cannot globally search then intersect.
        raw = self._call('query', query_embeddings=[vector],
            where={'product_id': {'$in': allowed_ids}}, n_results=min(top_k, len(allowed_ids)),
            include=['metadatas', 'distances'])
        try:
            ids, distances, metadata = raw['ids'][0], raw['distances'][0], raw['metadatas'][0]
            if len(ids) != len(distances) or len(ids) != len(metadata) or len(ids) != len(set(ids)):
                raise ValueError('SHAPE')
            result = []
            for pid, distance, meta in zip(ids, distances, metadata):
                if pid not in allowed_ids or meta['product_id'] != pid or meta['model_id'] != self.model_id or not isfinite(distance):
                    raise ValueError('SCOPE')
                if distance < -1e-5 or distance > 2.00001:
                    raise ValueError('DISTANCE')
                result.append(VectorMatch(product_id=pid, similarity=max(-1., min(1., 1. - distance)),
                    content_hash=meta['content_hash']))
            return result
        except (KeyError, TypeError, IndexError, ValueError) as exc:
            raise RetrievalError('VECTOR_STORE_INVALID_OUTPUT') from exc

    def delete(self, product_ids):
        if not isinstance(product_ids, list) or any(type(i) is not str or not i for i in product_ids):
            raise RetrievalError('VECTOR_STORE_INPUT_INVALID')
        if product_ids:
            self._call('delete', ids=product_ids)

    def close(self):
        if self.client is not None:
            self.client.delete_collection(self.collection.name)
            self.client = None
