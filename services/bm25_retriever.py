"""Local BM25 interface over already constrained documents. No external index."""
from collections import Counter
from math import log
import re
from pydantic import ValidationError
from models.retrieval_candidate import RetrievalHit, RetrievalError
from services.product_catalog_adapter import CatalogProduct


class BM25RetrievalError(RuntimeError):
    """Future index ports normalize known backend failures here."""


def tokenize(text):
    terms = re.findall(r'[a-z0-9_]+', text.casefold())
    for segment in re.findall(r'[\u4e00-\u9fff]+', text):
        terms.extend(segment[i:i + 2] for i in range(len(segment) - 1))
        if len(segment) == 1:
            terms.append(segment)
    return terms


def validate_documents(products):
    if not isinstance(products, list) or len(products) > 2000:
        raise RetrievalError('RETRIEVAL_INVALID_DOCUMENTS')
    try:
        values = [CatalogProduct.model_validate(p.model_dump()) for p in products]
    except (ValidationError, AttributeError) as exc:
        raise RetrievalError('RETRIEVAL_INVALID_DOCUMENTS') from exc
    if len({p.id for p in values}) != len(values):
        raise RetrievalError('RETRIEVAL_DUPLICATE_PRODUCT')
    return values


def document_text(product):
    # Catalog.name is the existing title field; no new product facts invented.
    return ' '.join([product.name, product.description, product.brand,
                     product.category, *product.features])


class BM25Retriever:
    def __init__(self, *, k1=1.5, b=.75):
        if type(k1) not in (float, int) or not 0 < k1 <= 10 or type(b) not in (float, int) or not 0 <= b <= 1:
            raise RetrievalError('RETRIEVAL_BM25_CONFIG_INVALID')
        self.k1, self.b = k1, b

    def retrieve(self, query, product_documents, *, top_k=100):
        if not isinstance(query, str) or len(query) > 2000 or type(top_k) is not int or not 1 <= top_k <= 2000:
            raise RetrievalError('RETRIEVAL_BM25_INPUT_INVALID')
        products = validate_documents(product_documents)
        terms = set(tokenize(query))
        if not products or not terms:
            return []
        counters = [Counter(tokenize(document_text(p))) for p in products]
        lengths = [sum(c.values()) for c in counters]
        average = sum(lengths) / len(lengths)
        frequencies = Counter(term for c in counters for term in c)
        hits = []
        for product, counts, length in zip(products, counters, lengths):
            score = 0.0
            for term in sorted(terms):
                tf = counts.get(term, 0)
                if not tf:
                    continue
                df = frequencies[term]
                idf = log(1 + (len(products) - df + .5) / (df + .5))
                score += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * length / average))
            if score:
                hits.append(RetrievalHit(product_id=product.id, score=score))
        return sorted(hits, key=lambda h: (-h.score, h.product_id))[:top_k]
