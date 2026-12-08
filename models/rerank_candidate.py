"""Only IDs/scores may be returned by a reranker, never modified product facts."""
from pydantic import Field, model_validator
from models.retrieval_candidate import RetrievalModel, Channel
from services.product_catalog_adapter import CatalogProduct
from models.retrieval_evidence import RetrievalEvidence
from models.schemas import ProductRecResult


class RerankCandidate(RetrievalModel):
    product_id: str = Field(min_length=1, max_length=64)
    score: float = Field(allow_inf_nan=False)  # CrossEncoder logits may be negative.


class RRFRank(RetrievalModel):
    source: Channel
    rank: int = Field(ge=1)
    contribution: float = Field(gt=0, allow_inf_nan=False)


class RRFCandidate(RetrievalModel):
    product: CatalogProduct
    ranks: list[RRFRank] = Field(min_length=1, max_length=3)
    rrf_score: float = Field(gt=0, allow_inf_nan=False)

    @model_validator(mode='after')
    def consistent(self):
        from math import isclose
        if len({r.source for r in self.ranks}) != len(self.ranks):
            raise ValueError('RRF_DUPLICATE_SOURCE')
        if not isclose(self.rrf_score, sum(r.contribution for r in self.ranks), rel_tol=1e-12):
            raise ValueError('RRF_SCORE_INVALID')
        return self


class FusionEvidence(RetrievalModel):
    product_id: str
    ranks: list[RRFRank]
    rrf_score: float = Field(gt=0, allow_inf_nan=False)


class SemanticEvidence(RetrievalModel):
    retrieval: RetrievalEvidence
    fusion: list[FusionEvidence] = Field(max_length=2000)
    rerank_ids: list[str] = Field(max_length=2000)
    without_rerank_ids: list[str] = Field(max_length=20)
    embedding_model_id: str
    reranker_model_id: str
    mode: str
    dense_latency_ms: float = Field(ge=0)
    rerank_latency_ms: float = Field(ge=0)


class SemanticRetrievalOutcome(RetrievalModel):
    products: list[CatalogProduct]
    result: ProductRecResult
    evidence: SemanticEvidence
