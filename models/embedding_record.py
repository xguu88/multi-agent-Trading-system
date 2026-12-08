"""Product-only vector records. Queries and user metadata cannot be stored."""
from pydantic import Field, model_validator
from models.retrieval_candidate import RetrievalModel
from services.product_catalog_adapter import CatalogProduct


class EmbeddingRecord(RetrievalModel):
    product_id: str = Field(min_length=1, max_length=64)
    embedding: list[float] = Field(min_length=1, max_length=4096)
    metadata: CatalogProduct
    model_id: str = Field(min_length=1, max_length=128)
    content_hash: str = Field(pattern=r'^[a-f0-9]{64}$')

    @model_validator(mode='after')
    def same_product(self):
        from math import isfinite
        if self.product_id != self.metadata.id:
            raise ValueError('EMBEDDING_PRODUCT_MISMATCH')
        if not all(isfinite(v) for v in self.embedding) or not any(self.embedding):
            raise ValueError('EMBEDDING_VECTOR_INVALID')
        return self


class VectorMatch(RetrievalModel):
    product_id: str = Field(min_length=1, max_length=64)
    similarity: float = Field(ge=-1, le=1, allow_inf_nan=False)
    content_hash: str = Field(pattern=r'^[a-f0-9]{64}$')
