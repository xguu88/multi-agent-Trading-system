"""Rerankers only emit permutations of IDs/scores, never product facts."""
from abc import ABC, abstractmethod
from copy import deepcopy
import json
from pydantic import ValidationError
from models.rerank_candidate import RerankCandidate
from models.retrieval_candidate import RetrievalError
from services.bm25_retriever import validate_documents, document_text
from services.embedding_service import local_model_identity


class Reranker(ABC):
    @abstractmethod
    def rerank(self, query, candidate_products) -> list[RerankCandidate]: ...


def checked_rerank(reranker, query, candidates):
    products = validate_documents(candidates)
    raw = reranker.rerank(query, deepcopy(products))
    try:
        if not isinstance(raw, list) or any(not isinstance(r, RerankCandidate) for r in raw):
            raise ValueError('FORMAT')
        values = [RerankCandidate.model_validate(r.model_dump()) for r in raw]
        ids = [r.product_id for r in values]
        if len(ids) != len(products) or len(set(ids)) != len(ids) or set(ids) != {p.id for p in products}:
            raise ValueError('PERMUTATION')
    except (ValidationError, ValueError) as exc:
        raise RetrievalError('RERANKER_INVALID_OUTPUT') from exc
    by_id = {p.id: p for p in products}
    return [by_id[r.product_id] for r in values]


class FakeReranker(Reranker):
    def __init__(self, order=None, *, error=None):
        self.order, self.error = order, error
        self.model_id, self.call_count = 'fake_reranker_fixture', 0

    def rerank(self, query, candidate_products):
        self.call_count += 1
        if self.error is not None:
            raise self.error
        ids = self.order if self.order is not None else [p.id for p in candidate_products]
        return [RerankCandidate(product_id=pid, score=float(len(ids) - i)) for i, pid in enumerate(ids)]


class CrossEncoderReranker(Reranker):
    def __init__(self, model_path, *, batch_size=32, max_length=256):
        self.path, self.model_id = local_model_identity(model_path)
        try:
            config = json.loads((self.path / 'config.json').read_text(encoding='utf-8'))
            architectures = config.get('architectures', [])
            if not any(isinstance(name, str) and name.endswith('ForSequenceClassification') for name in architectures):
                raise ValueError('CLASSIFICATION_CHECKPOINT_REQUIRED')
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            raise RetrievalError('RERANKER_CHECKPOINT_INVALID') from exc
        if type(batch_size) is not int or not 1 <= batch_size <= 128 or type(max_length) is not int or not 1 <= max_length <= 8192:
            raise RetrievalError('RERANKER_CONFIG_INVALID')
        self.batch_size, self.max_length, self.model = batch_size, max_length, None

    def load(self):
        if self.model is None:
            try:
                from sentence_transformers import CrossEncoder
                self.model = CrossEncoder(str(self.path), device='cpu', local_files_only=True,
                    trust_remote_code=False, max_length=self.max_length)
            except (ImportError, OSError, ValueError, RuntimeError) as exc:
                raise RetrievalError('RERANKER_MODEL_LOAD_FAILED') from exc
        return self

    def rerank(self, query, candidate_products):
        products = validate_documents(candidate_products)
        if not products:
            return []
        if type(query) is not str or not query.strip() or len(query) > 6000:
            raise RetrievalError('RERANKER_INPUT_INVALID')
        self.load()
        try:
            scores = self.model.predict([[query, document_text(p)] for p in products],
                batch_size=self.batch_size, show_progress_bar=False).tolist()
            if len(scores) != len(products):
                raise ValueError('SHAPE')
            results = [RerankCandidate(product_id=p.id, score=float(score)) for p, score in zip(products, scores)]
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            raise RetrievalError('RETRIEVAL_RERANK_FAILED') from exc
        # Stable ties preserve RRF provenance order.
        return sorted(results, key=lambda r: -r.score)
