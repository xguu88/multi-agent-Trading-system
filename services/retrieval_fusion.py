"""Ordered union only: no business scoring or relevance reranking."""
from pydantic import ValidationError
from models.retrieval_candidate import RetrievalCandidate, RetrievalHit, ChannelScore, RetrievalError
from services.bm25_retriever import validate_documents


class FusionRetriever:
    def fuse(self, product_documents, *, keyword_candidates, bm25_candidates, vector_candidates):
        products = {p.id: p for p in validate_documents(product_documents)}
        order, sources, scores = [], {}, {}
        for source, hits in (('keyword', keyword_candidates), ('bm25', bm25_candidates), ('vector', vector_candidates)):
            if not isinstance(hits, list) or len(hits) > 2000:
                raise RetrievalError('RETRIEVAL_INVALID_HITS')
            for raw in hits:
                try:
                    hit = RetrievalHit.model_validate(raw.model_dump())
                except (ValidationError, AttributeError) as exc:
                    raise RetrievalError('RETRIEVAL_INVALID_HITS') from exc
                if hit.product_id not in products:
                    raise RetrievalError('RETRIEVAL_FOREIGN_ID')
                if hit.product_id not in sources:
                    order.append(hit.product_id)
                    sources[hit.product_id], scores[hit.product_id] = [], []
                if source not in sources[hit.product_id]:
                    sources[hit.product_id].append(source)
                    scores[hit.product_id].append(ChannelScore(source=source, score=hit.score))
        return [RetrievalCandidate(product=products[key], sources=sources[key],
            channel_scores=scores[key]) for key in order]


class RRFFusionRetriever:
    """Opt-in RRF; legacy ordered-union FusionRetriever is unchanged."""
    def __init__(self, *, k=60):
        if type(k) is not int or not 1 <= k <= 10000:
            raise RetrievalError('RRF_CONFIG_INVALID')
        self.k = k

    def fuse(self, product_documents, *, keyword_candidates=(), bm25_candidates=(), vector_candidates=()):
        from models.rerank_candidate import RRFCandidate, RRFRank
        products = {p.id: p for p in validate_documents(product_documents)}
        ranks = {}
        for source, hits in (('keyword', keyword_candidates), ('bm25', bm25_candidates), ('vector', vector_candidates)):
            if not isinstance(hits, (list, tuple)) or len(hits) > 2000:
                raise RetrievalError('RETRIEVAL_INVALID_HITS')
            seen = set()
            for raw in hits:
                if not isinstance(raw, RetrievalHit):
                    raise RetrievalError('RETRIEVAL_INVALID_HITS')
                hit = RetrievalHit.model_validate(raw.model_dump())
                if hit.product_id not in products:
                    raise RetrievalError('RETRIEVAL_FOREIGN_ID')
                if hit.product_id in seen:
                    continue
                seen.add(hit.product_id)
                rank = len(seen)
                ranks.setdefault(hit.product_id, []).append(RRFRank(source=source, rank=rank,
                    contribution=1. / (self.k + rank)))
        values = [RRFCandidate(product=products[pid], ranks=provenance,
            rrf_score=sum(p.contribution for p in provenance)) for pid, provenance in ranks.items()]
        return sorted(values, key=lambda c: (-c.rrf_score, c.product.id))
