"""Safe execution evidence: IDs/filter names only, never raw user facts."""
from typing import Literal
from pydantic import Field, model_validator
from models.retrieval_candidate import RetrievalModel
from models.schemas import ProductRecResult
from services.product_catalog_adapter import CatalogProduct


class RetrievalEvidence(RetrievalModel):
    case_id: str = Field(pattern=r'^[a-zA-Z0-9_-]{1,64}$')
    query_hash: str = Field(pattern=r'^[a-f0-9]{64}$')
    catalog_hash: str = Field(pattern=r'^[a-f0-9]{64}$')
    top_k: int = Field(ge=1, le=20)
    filters_applied: list[Literal['category', 'price_min', 'price_max', 'brand',
        'excluded_brand', 'positive_features', 'negative_features', 'occasion']]
    keyword_candidates: list[str] = Field(max_length=2000)
    bm25_candidates: list[str] = Field(max_length=2000)
    vector_candidates: list[str] = Field(max_length=2000)
    fusion_candidates: list[str] = Field(max_length=2000)
    result_ids: list[str] = Field(max_length=20)
    latency_ms: float = Field(ge=0, allow_inf_nan=False)
    source: Literal['catalog_exact', 'hybrid_fake_vector', 'hybrid_vector_port']
    status: Literal['SUCCESS', 'EMPTY', 'FAILED']
    error_code: str | None = Field(default=None, pattern=r'^[A-Z][A-Z0-9_]{0,63}$')

    @model_validator(mode='after')
    def coherent(self):
        if len(self.result_ids) > self.top_k or len(set(self.result_ids)) != len(self.result_ids):
            raise ValueError('RETRIEVAL_RESULT_LIMIT_INVALID')
        if not set(self.result_ids) <= set(self.fusion_candidates):
            raise ValueError('RETRIEVAL_RESULT_NOT_FUSED')
        if (self.status == 'SUCCESS') != bool(self.result_ids):
            raise ValueError('RETRIEVAL_STATUS_INVALID')
        if self.status != 'SUCCESS' and not self.error_code:
            raise ValueError('RETRIEVAL_ERROR_CODE_REQUIRED')
        return self


class RetrievalOutcome(RetrievalModel):
    products: list[CatalogProduct] = Field(max_length=20)
    result: ProductRecResult
    evidence: RetrievalEvidence
