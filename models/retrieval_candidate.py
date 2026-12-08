"""Isolated retrieval contracts. Scores are provenance, not business ranking."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator
from services.product_catalog_adapter import CatalogProduct

Channel = Literal['keyword', 'bm25', 'vector']


class RetrievalModel(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', frozen=True,
                              revalidate_instances='always')


class RetrievalHit(RetrievalModel):
    product_id: str = Field(min_length=1, max_length=64)
    score: float = Field(ge=0, allow_inf_nan=False)


class ChannelScore(RetrievalModel):
    source: Channel
    score: float = Field(ge=0, allow_inf_nan=False)


class RetrievalCandidate(RetrievalModel):
    product: CatalogProduct
    sources: list[Channel] = Field(min_length=1, max_length=3)
    channel_scores: list[ChannelScore] = Field(min_length=1, max_length=3)

    @model_validator(mode='after')
    def consistent_sources(self):
        if len(set(self.sources)) != len(self.sources) or self.sources != [s.source for s in self.channel_scores]:
            raise ValueError('RETRIEVAL_SOURCE_INVALID')
        return self


class RetrievalError(ValueError):
    def __init__(self, code, *, cause_code=None, evidence=None):
        self.code = self.error_code = code
        self.stage = 'RETRIEVAL'
        self.cause_code, self.evidence = cause_code, evidence
        super().__init__(code)
