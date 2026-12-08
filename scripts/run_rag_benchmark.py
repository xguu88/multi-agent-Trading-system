"""Compare frozen queries with production rule scoring and hybrid scoring."""
import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agents.product_rec_agent import ProductRecAgent
from evaluation.metrics.ranking_metrics import ranking_metrics
from scripts.build_product_vector_index import catalog
from services.hybrid_retrieval import blend_candidates
from services.product_vector_service import ProductVectorService
from scripts.load_test_agents import percentile


def summary(values):
    return {"count": len(values), "mean": sum(values)/len(values),
            **{f"p{p}": percentile(values, p) for p in [50, 95, 99]}}


async def main():
    dataset = json.loads((ROOT/'evaluation/datasets/rag_retrieval_benchmark.json').read_text(encoding='utf-8'))
    products = await catalog()
    service = ProductVectorService()
    start = time.perf_counter()
    count = await service.build_index(products)
    build_ms = (time.perf_counter()-start)*1000
    records = []
    # Build once, then each measured search embeds only the query.
    for case in dataset['cases']:
        intent = ProductRecAgent._build_search_intent(case['query'], None)
        started = time.perf_counter()
        rule = (ProductRecAgent._filter_and_score(products, intent)
                if intent['has_constraints'] or intent['has_soft_preferences'] else products)
        rule_ms = (time.perf_counter()-started)*1000
        start = time.perf_counter()
        result = await service.semantic_search(case['query'], 18)
        scores = {hit['product_id']: hit['similarity'] for hit in result['hits']}
        filtered = ProductRecAgent._filter_and_score(products, intent)
        variants = {}
        phase_timings = {}
        for weight in [0.2, 0.3, 0.4]:
            merged = blend_candidates(filtered, scores, weight,
                                      phase_timings if weight == 0.4 else None)
            variants[str(weight)] = [p.product_id for p in merged[:5]]
        elapsed = (time.perf_counter()-start)*1000
        relevance = dict.fromkeys(case['relevant_product_ids'], 1)
        outputs = {'rule': [p.product_id for p in rule[:5]], **variants}
        records.append({**case, 'outputs': outputs, 'metrics': {
            name: ranking_metrics(ids, relevance) if relevance else {'no_match': float(not ids)}
            for name, ids in outputs.items()}, 'timings': {**result['timings'], **phase_timings, 'rule_ms': rule_ms, 'hybrid_ms': elapsed}})
    aggregates = {}
    for split in ['development', 'evaluation']:
        rows = [r for r in records if r['split'] == split and r['relevant_product_ids']]
        aggregates[split] = {mode: {metric: sum(r['metrics'][mode][metric] for r in rows)/len(rows)
                          for metric in rows[0]['metrics'][mode]} for mode in ['rule', '0.2', '0.3', '0.4']}
    report = {'dataset_size': len(records), 'index_size': count, 'build_ms': build_ms,
              'model': service.model_name, 'vector_store': 'Chroma PersistentClient', 'results': records,
              'aggregate': aggregates, 'latency_ms': {key: summary([r['timings'][key] for r in records])
               for key in ['embedding_ms', 'vector_ms', 'merge_ms', 'rerank_ms', 'hybrid_ms', 'rule_ms']},
              'limits': dataset['limits'], 'no_match': {mode: sum(r['metrics'][mode]['no_match'] for r in records if not r['relevant_product_ids'])/5 for mode in ['rule','0.2','0.3','0.4']}}
    output = ROOT/'evaluation_reports/rag_benchmark_results.json'
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = ['# RAG Benchmark', '', f"Cases: {len(records)}; index size: {count}; model: {service.model_name}",
             '', '| Split / Mode | Recall@5 | NDCG@5 |', '|---|---:|---:|']
    for split, modes in aggregates.items():
        for mode, metrics in modes.items():
            lines.append(f"| {split}/{mode} | {metrics['recall_at_5']:.2%} | {metrics['ndcg_at_5']:.2%} |")
    lines += ['', '```json', json.dumps(report['latency_ms'], indent=2), '```', '', dataset['limits'],
              '', 'Direct local service timing; MCP, Agent and HTTP timing must be reported separately.']
    (ROOT/'evaluation_reports/RAG_RETRIEVAL_METRICS.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k != 'results'}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    asyncio.run(main())
