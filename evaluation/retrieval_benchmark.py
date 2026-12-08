"""Evidence-only retrieval evaluator plus an explicitly separate offline collector."""
from collections import Counter
import hashlib
import json
from math import log2
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Literal

from pydantic import Field, model_validator
from models.query_intent_schema import ValidatedUserIntent
from models.retrieval_candidate import RetrievalModel, RetrievalError
from models.retrieval_evidence import RetrievalEvidence

ROOT = Path(__file__).resolve().parents[1]


class RelevanceJudgment(RetrievalModel):
    product_id: str = Field(min_length=1, max_length=64)
    grade: int = Field(ge=1, le=3)


class RetrievalCase(RetrievalModel):
    case_id: str = Field(pattern=r'^[a-z][a-z0-9_]{0,63}$')
    category: Literal['exact', 'semantic', 'long_text', 'negation', 'budget', 'combined', 'unknown']
    query: str = Field(min_length=1, max_length=2000)
    intent: ValidatedUserIntent
    top_k: int = Field(ge=1, le=20)
    relevance: list[RelevanceJudgment] = Field(max_length=2000)

    @model_validator(mode='after')
    def coherent(self):
        if self.intent.effective_query != self.query or self.intent.raw_query != self.query:
            raise ValueError('RETRIEVAL_CASE_QUERY_MISMATCH')
        if len({r.product_id for r in self.relevance}) != len(self.relevance):
            raise ValueError('RETRIEVAL_CASE_DUPLICATE_JUDGMENT')
        return self


def load_cases(path=None):
    path = Path(path) if path is not None else ROOT / 'evaluation/retrieval_cases.json'
    values = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(values, list):
        raise ValueError('RETRIEVAL_CASES_INVALID')
    cases = [RetrievalCase.model_validate(v) for v in values]
    if len({c.case_id for c in cases}) != len(cases):
        raise ValueError('RETRIEVAL_CASE_DUPLICATE')
    return cases


def _ratio(n, d, eligible, missing):
    return {'numerator': n, 'denominator': d, 'rate': n / d if d else None,
            'eligible': eligible, 'missing': missing}


def _percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    x = (len(values) - 1) * p
    lower = int(x)
    return values[lower] + (values[min(lower + 1, len(values) - 1)] - values[lower]) * (x - lower)


def _violates(product, intent):
    """Independent evaluation oracle, never used to recall/filter products."""
    features = {v.casefold() for v in product.features}
    return bool((intent.categories and product.category not in intent.categories)
        or (intent.brands and product.brand.casefold() not in {b.casefold() for b in intent.brands})
        or product.brand.casefold() in {b.casefold() for b in intent.excluded_brands}
        or (intent.price_min is not None and product.price < intent.price_min)
        or (intent.price_max is not None and product.price > intent.price_max)
        or not {f.casefold() for f in intent.positive_features} <= features
        or features & {f.casefold() for f in intent.negative_features}
        or (intent.occasion is not None and intent.occasion.casefold() not in features))


class RetrievalBenchmarkEvaluator:
    def evaluate(self, cases, evidence, *, products):
        # No services imported/called by this evaluator, including ranking.
        from services.product_catalog_adapter import CatalogProduct
        products = [CatalogProduct.model_validate(p.model_dump()) for p in products]
        by_id = {p.id: p for p in products}
        if len(by_id) != len(products):
            raise ValueError('RETRIEVAL_CATALOG_DUPLICATE')
        payload = [p.model_dump(mode='json') for p in sorted(products, key=lambda p: p.id)]
        fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=True,
            separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        cases = [RetrievalCase.model_validate(c.model_dump()) for c in cases]
        lookup = {c.case_id: c for c in cases}
        if len(lookup) != len(cases):
            raise ValueError('RETRIEVAL_CASE_DUPLICATE')
        if any(r.product_id not in by_id for c in cases for r in c.relevance):
            raise ValueError('RETRIEVAL_JUDGMENT_UNKNOWN_PRODUCT')
        rows = {}
        for raw in evidence:
            row = RetrievalEvidence.model_validate(raw.model_dump())
            source = 'before' if row.source == 'catalog_exact' else 'after'
            key = (source, row.case_id)
            if row.case_id not in lookup or key in rows:
                raise ValueError('RETRIEVAL_EVIDENCE_CASE_INVALID')
            case = lookup[row.case_id]
            if (row.catalog_hash != fingerprint or row.top_k != case.top_k
                    or row.query_hash != hashlib.sha256(case.query.encode()).hexdigest()):
                raise ValueError('RETRIEVAL_EVIDENCE_CONTEXT_MISMATCH')
            # Foreign output IDs are retained and counted as violations, not dropped.
            rows[key] = row
        total = len(cases)
        report = {'total_cases': total, 'catalog_size': len(products), 'catalog_hash': fingerprint,
                  'case_results': [], 'comparison': {}}
        for source in ('before', 'after'):
            hit_n = recall_d = precision_d = mrr_n = ndcg_n = 0
            observed = labeled = violation_n = empty_n = failed_n = returned = diversity_n = diversity_d = 0
            latencies, covered = [], set()
            for case in cases:
                row = rows.get((source, case.case_id))
                if row is None:
                    continue
                observed += 1
                ids = row.result_ids
                relevance = {r.product_id: r.grade for r in case.relevance}
                hit_n += sum(pid in relevance for pid in ids)
                recall_d += len(relevance)
                precision_d += len(ids)
                returned += len(ids)
                violation_n += sum(pid not in by_id or _violates(by_id[pid], case.intent) for pid in ids)
                empty_n += int(not ids)
                failed_n += int(row.status == 'FAILED')
                categories = {by_id[pid].category for pid in row.fusion_candidates if pid in by_id}
                diversity_n += len(categories)
                diversity_d += len(row.fusion_candidates)
                covered.update(pid for pid in ids if pid in by_id)
                latencies.append(row.latency_ms)
                if relevance:
                    labeled += 1
                    mrr_n += next((1 / rank for rank, pid in enumerate(ids, 1) if pid in relevance), 0)
                    dcg = sum((2 ** relevance.get(pid, 0) - 1) / log2(rank + 1)
                              for rank, pid in enumerate(ids, 1))
                    ideal = sum((2 ** grade - 1) / log2(rank + 1) for rank, grade in
                        enumerate(sorted(relevance.values(), reverse=True)[:case.top_k], 1))
                    ndcg_n += dcg / ideal
            missing = total - observed
            report[source] = {
                'recall_at_k': _ratio(hit_n, recall_d, observed, missing),
                'precision_at_k': _ratio(hit_n, precision_d, observed, missing),
                'mrr': {**_ratio(mrr_n, labeled, labeled, missing), 'unlabeled': observed - labeled},
                'ndcg_at_k': {**_ratio(ndcg_n, labeled, labeled, missing), 'unlabeled': observed - labeled},
                'constraint_violation_rate': _ratio(violation_n, returned, observed, missing),
                'empty_result_rate': _ratio(empty_n, observed, observed, missing),
                'failure_rate': _ratio(failed_n, observed, observed, missing),
                'candidate_diversity': _ratio(diversity_n, diversity_d, observed, missing),
                'coverage': _ratio(len(covered), len(products) if observed else 0, observed, missing),
                'latency_ms': {'count': len(latencies), 'missing': missing,
                    'mean': mean(latencies) if latencies else None, 'p50': _percentile(latencies, .5),
                    'p95': _percentile(latencies, .95), 'p99': _percentile(latencies, .99)},
            }
        for case in cases:
            report['case_results'].append({'case_id': case.case_id, 'category': case.category,
                'before': rows[('before', case.case_id)].model_dump(mode='json') if ('before', case.case_id) in rows else None,
                'after': rows[('after', case.case_id)].model_dump(mode='json') if ('after', case.case_id) in rows else None})
        paired = [c for c in cases if ('before', c.case_id) in rows and ('after', c.case_id) in rows]
        paired_report = (self.evaluate(paired, [r for c in paired for r in (rows[('before', c.case_id)],
            rows[('after', c.case_id)])], products=products) if paired and len(paired) != total else report)
        report['comparison']['paired_cases'] = len(paired)
        for name in ('recall_at_k', 'precision_at_k', 'mrr', 'ndcg_at_k', 'constraint_violation_rate',
                     'empty_result_rate', 'candidate_diversity', 'coverage'):
            before, after = paired_report['before'][name]['rate'], paired_report['after'][name]['rate']
            report['comparison'][name + '_change'] = after - before if paired and before is not None and after is not None else None
        return report


RetrievalBenchmark = RetrievalBenchmarkEvaluator


def collect_evidence(cases, catalog, hybrid, *, ranking):
    """Explicit offline collector. Evaluator never calls this function."""
    from services.hybrid_product_retriever import catalog_hash, filter_names
    from services.product_retrieval_service import ProductRetrievalService
    products = catalog.list_products()
    fingerprint = catalog_hash(products)
    baseline, rows = ProductRetrievalService(catalog), []
    for case in cases:
        start = perf_counter()
        pool = baseline.search_products(case.intent)
        ranked = ranking.rank(case.intent, pool)[:case.top_k]
        rows.append(RetrievalEvidence(case_id=case.case_id, source='catalog_exact',
            query_hash=hashlib.sha256(case.query.encode()).hexdigest(), catalog_hash=fingerprint,
            top_k=case.top_k, filters_applied=filter_names(case.intent), keyword_candidates=[],
            bm25_candidates=[], vector_candidates=[], fusion_candidates=[p.id for p in pool],
            result_ids=[p.id for p in ranked], latency_ms=(perf_counter() - start) * 1000,
            status='SUCCESS' if ranked else 'EMPTY',
            error_code=None if ranked else 'RETRIEVAL_EMPTY_RESULT'))
        try:
            outcome = hybrid.retrieve(case.intent, top_k=case.top_k, case_id=case.case_id)
        except RetrievalError as exc:
            if exc.evidence is None:
                raise  # Do not fabricate observations for an unobserved stage.
            rows.append(exc.evidence)
        else:
            rows.append(outcome.evidence)
    return rows


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=Path, default=ROOT / 'evaluation/retrieval_cases.json')
    parser.add_argument('--catalog', type=Path, default=ROOT / 'data/products.json')
    parser.add_argument('--evidence', type=Path)
    parser.add_argument('--save-evidence', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'evaluation/reports/retrieval_ab_result.json')
    args = parser.parse_args(argv)
    protected = {p.resolve() for p in (args.cases, args.catalog, args.evidence) if p}
    outputs = [p.resolve() for p in (args.output, args.save_evidence) if p]
    if len(set(outputs)) != len(outputs) or set(outputs) & protected:
        raise ValueError('RETRIEVAL_REPORT_PATH_CONFLICT')
    from services.product_catalog_adapter import ProductCatalogAdapter
    cases, catalog = load_cases(args.cases), ProductCatalogAdapter(args.catalog)
    if args.evidence:
        rows = [RetrievalEvidence.model_validate(v) for v in
                json.loads(args.evidence.read_text(encoding='utf-8'))]
    else:
        from services.hybrid_product_retriever import HybridProductRetriever
        from services.product_ranking_service import ProductRankingService
        from services.vector_retriever import FakeVectorRetriever
        ranking = ProductRankingService()
        # Empty fake hits, NOT relevance labels used as simulated vector output.
        hybrid = HybridProductRetriever(catalog, ranking=ranking, vector=FakeVectorRetriever())
        rows = collect_evidence(cases, catalog, hybrid, ranking=ranking)
    report = RetrievalBenchmarkEvaluator().evaluate(cases, rows, products=catalog.list_products())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    if args.save_evidence:
        args.save_evidence.parent.mkdir(parents=True, exist_ok=True)
        args.save_evidence.write_text(json.dumps([r.model_dump(mode='json') for r in rows],
            ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'case_results'}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
