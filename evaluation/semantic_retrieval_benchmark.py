"""Step8 offline paired experiment; evaluator NEVER executes retrieval/models."""
import json
from pathlib import Path
from time import perf_counter
from typing import Literal

from pydantic import Field, model_validator
from models.query_intent_schema import ValidatedUserIntent
from models.retrieval_candidate import RetrievalModel, RetrievalError
from models.retrieval_evidence import RetrievalEvidence
from models.rerank_candidate import SemanticEvidence
from evaluation.retrieval_benchmark import (RelevanceJudgment, RetrievalCase,
    RetrievalBenchmarkEvaluator, _ratio)

ROOT = Path(__file__).resolve().parents[1]


class SemanticCase(RetrievalModel):
    case_id: str = Field(pattern=r'^[a-z][a-z0-9_]{0,63}$')
    category: Literal['exact', 'semantic', 'long_context', 'preference', 'negation', 'budget']
    query: str = Field(min_length=1, max_length=2000)
    intent: ValidatedUserIntent
    top_k: int = Field(ge=1, le=20)
    relevance: list[RelevanceJudgment] = Field(max_length=2000)

    @model_validator(mode='after')
    def coherent(self):
        if self.query != self.intent.effective_query or self.query != self.intent.raw_query:
            raise ValueError('SEMANTIC_CASE_QUERY_MISMATCH')
        if len({r.product_id for r in self.relevance}) != len(self.relevance):
            raise ValueError('SEMANTIC_CASE_DUPLICATE_JUDGMENT')
        return self


class SemanticBenchmarkEvidence(RetrievalModel):
    variant: Literal['STEP7', 'SEMANTIC']
    retrieval: RetrievalEvidence
    semantic: SemanticEvidence | None = None
    rss_bytes: int | None = Field(default=None, ge=0)
    process_peak_rss_bytes: int | None = Field(default=None, ge=0)

    @model_validator(mode='after')
    def same_observation(self):
        if self.variant == 'SEMANTIC':
            if self.semantic is None or self.semantic.retrieval != self.retrieval:
                raise ValueError('SEMANTIC_EVIDENCE_REQUIRED')
        elif self.semantic is not None:
            raise ValueError('STEP7_HAS_NO_SEMANTIC_OBSERVATION')
        return self


def load_cases(path=None):
    values = json.loads((Path(path) if path else ROOT / 'evaluation/semantic_retrieval_cases.json').read_text(encoding='utf-8'))
    if not isinstance(values, list):
        raise ValueError('SEMANTIC_CASES_INVALID')
    cases = [SemanticCase.model_validate(v) for v in values]
    if len({c.case_id for c in cases}) != len(cases):
        raise ValueError('SEMANTIC_CASE_DUPLICATE')
    return cases


def _metric_case(case):
    # Only metric schema compatibility; original cases/evidence are not mutated.
    data = case.model_dump()
    data['category'] = {'long_context': 'long_text', 'preference': 'combined'}.get(case.category, case.category)
    return RetrievalCase.model_validate(data)


class SemanticRetrievalEvaluator:
    def evaluate(self, cases, evidence, *, products):
        cases = [SemanticCase.model_validate(c.model_dump()) for c in cases]
        rows, projected, without = {}, [], []
        for raw in evidence:
            row = SemanticBenchmarkEvidence.model_validate(raw.model_dump())
            key = (row.variant, row.retrieval.case_id)
            if key in rows:
                raise ValueError('SEMANTIC_EVIDENCE_DUPLICATE')
            rows[key] = row
            # Existing metric engine labels sides by source. This is a private
            # classification view, NOT a claim STEP7 was catalog_exact retrieval.
            source = 'catalog_exact' if row.variant == 'STEP7' else 'hybrid_vector_port'
            projected.append(row.retrieval.model_copy(update={'source': source}))
            if row.semantic is not None and row.retrieval.error_code not in (
                    'RETRIEVAL_BM25_FAILED', 'RETRIEVAL_VECTOR_FAILED'):
                ids = row.semantic.without_rerank_ids
                base = row.retrieval.model_copy(update={'source': 'catalog_exact', 'result_ids': ids,
                    'status': 'SUCCESS' if ids else 'EMPTY',
                    'error_code': None if ids else 'RETRIEVAL_EMPTY_RESULT'})
                without.extend([base, row.retrieval.model_copy(update={'source': 'hybrid_vector_port'})])
        metric_cases = [_metric_case(c) for c in cases]
        engine = RetrievalBenchmarkEvaluator()
        report = engine.evaluate(metric_cases, projected, products=products)
        gain_report = engine.evaluate(metric_cases, without, products=products)
        semantic_cases = [c for c in metric_cases if c.category == 'semantic']
        ids = {c.case_id for c in semantic_cases}
        semantic_report = engine.evaluate(semantic_cases, [r for r in projected if r.case_id in ids], products=products)
        for side in ('before', 'after'):
            report[side]['semantic_recall'] = semantic_report[side]['recall_at_k']
        report['rerank_gain'] = {'definition': 'NDCG@K after rerank+business ranking minus SAME fused candidates+business ranking',
            'without_rerank': gain_report['before']['ndcg_at_k'],
            'with_rerank': gain_report['after']['ndcg_at_k'],
            'gain': gain_report['comparison']['ndcg_at_k_change']}
        report['memory_usage'] = {}
        for variant in ('STEP7', 'SEMANTIC'):
            matching = [r for (v, _), r in rows.items() if v == variant]
            rss = [r.rss_bytes for r in matching if r.rss_bytes is not None]
            peaks = [r.process_peak_rss_bytes for r in matching if r.process_peak_rss_bytes is not None]
            report['memory_usage'][variant.lower()] = {'sample_count': len(rss),
                'max_sampled_rss_bytes': max(rss) if rss else None,
                'process_lifetime_peak_rss_bytes': max(peaks) if peaks else None,
                'scope': 'same process with BOTH models resident; not per-request allocation or attributable branch peak'}
        report['case_results'] = [{'case_id': c.case_id, 'category': c.category,
            'before': rows[('STEP7', c.case_id)].model_dump(mode='json') if ('STEP7', c.case_id) in rows else None,
            'after': rows[('SEMANTIC', c.case_id)].model_dump(mode='json') if ('SEMANTIC', c.case_id) in rows else None} for c in cases]
        report['modes'] = sorted({r.semantic.mode for r in rows.values() if r.semantic is not None})
        return report


def process_memory():
    """Actual native process memory; null on unsupported OS, never estimate."""
    import sys
    if sys.platform != 'win32':
        return None, None
    import ctypes
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD),
            ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
            ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
            ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
            ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    function = kernel.K32GetProcessMemoryInfo
    function.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    function.restype = wintypes.BOOL
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    if not function(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return None, None
    return counters.WorkingSetSize, counters.PeakWorkingSetSize


def collect_evidence(cases, *, before, after, progress=None):
    rows = []
    for i, case in enumerate(cases, 1):
        outcome = before.retrieve(case.intent, top_k=case.top_k, case_id=case.case_id)
        rss, peak = process_memory()
        rows.append(SemanticBenchmarkEvidence(variant='STEP7', retrieval=outcome.evidence,
            rss_bytes=rss, process_peak_rss_bytes=peak))
        try:
            result = after.retrieve(case.intent, top_k=case.top_k, case_id=case.case_id)
        except RetrievalError as exc:
            if not isinstance(exc.evidence, SemanticEvidence):
                raise
            observed = exc.evidence
        else:
            observed = result.evidence
        rss, peak = process_memory()
        rows.append(SemanticBenchmarkEvidence(variant='SEMANTIC', retrieval=observed.retrieval,
            semantic=observed, rss_bytes=rss, process_peak_rss_bytes=peak))
        if progress is not None and i % 25 == 0:
            progress(i)
    return rows


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=Path, default=ROOT / 'evaluation/semantic_retrieval_cases.json')
    parser.add_argument('--catalog', type=Path, default=ROOT / 'data/products.json')
    parser.add_argument('--embedding-model-path', type=Path)
    parser.add_argument('--reranker-model-path', type=Path)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--evidence', type=Path)
    parser.add_argument('--save-evidence', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'evaluation/reports/semantic_retrieval_result.json')
    args = parser.parse_args(argv)
    if not args.evidence and (args.embedding_model_path is None or args.reranker_model_path is None):
        parser.error('both local model paths are required; no automatic fake fallback')
    if not 1 <= args.threads <= 16:
        parser.error('threads must be 1..16')
    protected = {p.resolve() for p in (args.cases, args.catalog, args.evidence) if p}
    outputs = [p.resolve() for p in (args.output, args.save_evidence) if p]
    if len(set(outputs)) != len(outputs) or protected & set(outputs):
        raise ValueError('SEMANTIC_REPORT_PATH_CONFLICT')
    from services.product_catalog_adapter import ProductCatalogAdapter
    cases, catalog = load_cases(args.cases), ProductCatalogAdapter(args.catalog)
    if args.evidence:
        rows = [SemanticBenchmarkEvidence.model_validate(v) for v in json.loads(args.evidence.read_text(encoding='utf-8'))]
    else:
        import torch
        torch.set_num_threads(args.threads)
        from services.embedding_service import SentenceTransformerEmbeddingProvider
        from services.reranker import CrossEncoderReranker
        from services.vector_store import ChromaVectorStore
        from services.semantic_retriever import SemanticRetriever, SemanticHybridRetriever
        from services.hybrid_product_retriever import HybridProductRetriever
        from services.vector_retriever import FakeVectorRetriever
        tick = perf_counter()
        provider = SentenceTransformerEmbeddingProvider(args.embedding_model_path).load()
        reranker = CrossEncoderReranker(args.reranker_model_path).load()
        print('MODELS_LOADED_MS', round((perf_counter() - tick) * 1000, 3), flush=True)
        store = ChromaVectorStore(model_id=provider.model_id, dimension=provider.dimension)
        try:
            dense = SemanticRetriever(provider, store)
            tick = perf_counter()
            dense.index_products(catalog.list_products())
            print('INDEX_BUILT_MS', round((perf_counter() - tick) * 1000, 3), flush=True)
            rows = collect_evidence(cases, before=HybridProductRetriever(catalog, vector=FakeVectorRetriever()),
                after=SemanticHybridRetriever(catalog, dense=dense, reranker=reranker),
                progress=lambda n: print('COMPLETED_CASES', n, flush=True))
        finally:
            store.close()
    report = SemanticRetrievalEvaluator().evaluate(cases, rows, products=catalog.list_products())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    if args.save_evidence:
        args.save_evidence.parent.mkdir(parents=True, exist_ok=True)
        args.save_evidence.write_text(json.dumps([r.model_dump(mode='json') for r in rows],
            ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'case_results'}, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
