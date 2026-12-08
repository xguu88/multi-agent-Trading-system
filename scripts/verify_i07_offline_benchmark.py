"""Run the existing frozen RAG benchmark on a new isolated local index only.

Also measure two-pass ProductRec with those SAME real vector hits. No database,
MCP, HTTP, paid LLM, production index or historical benchmark report is used/written.
"""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', ANONYMIZED_TELEMETRY='FALSE')
connect = socket.socket.connect
def offline_connect(self, address):
    if isinstance(address, tuple) and address[0] in ('localhost', '127.0.0.1', '::1'):
        return connect(self, address)
    raise RuntimeError('Offline benchmark: external network blocked')
socket.socket.connect = offline_connect

from agents.product_rec_agent import MOCK_PRODUCTS, SEMANTIC_CANDIDATES, ProductRecAgent
from config import get_settings
from evaluation.metrics.ranking_metrics import ranking_metrics
from scripts import run_rag_benchmark as existing
from services.product_vector_service import ProductVectorService
from services.recommendation_validation import select_products


def aggregate(rows):
    relevant = [r for r in rows if r['relevant_product_ids']]
    empty = [r for r in rows if not r['relevant_product_ids']]
    return {**{key: sum(r['metrics'][key] for r in relevant)/len(relevant)
               for key in ['recall_at_5', 'ndcg_at_5', 'precision_at_5', 'hit_rate_at_5']},
            'no_match_accuracy': sum(not r['ids'] for r in empty)/len(empty) if empty else None,
            'hard_constraint_accuracy': sum(r['hard_constraints_pass'] for r in rows)/len(rows),
            'productrec_latency_ms': existing.summary([r['latency_ms'] for r in rows])}


async def evaluate(phase):
    workspace = ROOT/'.test_runs'/('isolated-i07-benchmark-'+uuid.uuid4().hex)
    (workspace/'evaluation/datasets').mkdir(parents=True)
    (workspace/'evaluation_reports').mkdir()
    original = ROOT/'evaluation/datasets/rag_retrieval_benchmark.json'
    shutil.copyfile(original, workspace/'evaluation/datasets/rag_retrieval_benchmark.json')
    products = [p.model_copy(deep=True) for p in [*MOCK_PRODUCTS, *SEMANTIC_CANDIDATES]]
    hits = {}
    class IsolatedVector(ProductVectorService):
        async def semantic_search(self, query, top_k=10):
            result = await super().semantic_search(query, top_k)
            hits[query] = result
            return result
    async def catalog(): return [p.model_copy(deep=True) for p in products]
    existing.ROOT = workspace
    existing.catalog = catalog
    existing.ProductVectorService = lambda: IsolatedVector(path=workspace/'vectors')
    # Executes the original benchmark code and real cached CPU BGE+Chroma.
    await existing.main()
    retrieval = json.loads((workspace/'evaluation_reports/rag_benchmark_results.json').read_text(encoding='utf-8'))
    class Source:
        product_repository = None
        async def search_products(self): return [p.model_copy(deep=True) for p in products]
        async def semantic_search_products(self, query, top_k): return hits[query]
    class NoLLM:
        async def ainvoke(self, *args): raise AssertionError('No LLM allowed')
    agent = ProductRecAgent()
    agent.product_query_service, agent.llm = Source(), NoLLM()
    rows = []
    for case in retrieval['results']:
        start = time.perf_counter()
        recalled = await agent.run(query=case['query'], num_items=10)
        ranked = await agent.run(query=case['query'], candidates=recalled.products,
                                num_items=len(recalled.products) or 5, strategy='relevance')
        selected = select_products(recalled.products, ranked.products,
                                   {p.product_id for p in products if p.stock > 0}, 5)
        elapsed = (time.perf_counter()-start)*1000
        intent = agent._build_search_intent(case['query'], None)
        ids = [p.product_id for p in selected]
        rows.append({'id': case['id'], 'split': case['split'], 'relevant_product_ids': case['relevant_product_ids'],
                     'ids': ids, 'scores': [p.score for p in selected],
                     'metrics': ranking_metrics(ids, dict.fromkeys(case['relevant_product_ids'], 1)),
                     'hard_constraints_pass': all((not intent['category'] or p.category==intent['category'])
                        and (not intent['brand'] or p.brand.lower()==intent['brand'].lower())
                        and (intent['min_price'] is None or p.price>=intent['min_price'])
                        and (intent['max_price'] is None or p.price<=intent['max_price']) for p in selected),
                     'latency_ms': elapsed, 'success': recalled.success and ranked.success})
    report = {'phase': phase, 'dataset_sha256': hashlib.sha256(original.read_bytes()).hexdigest(),
              'catalog': 'Frozen source MOCK_PRODUCTS + SEMANTIC_CANDIDATES, 18 products',
              'semantic_weight': get_settings().rag_semantic_weight,
              'isolation': 'new temporary index, local cached BGE, no database/MCP/LLM',
              'existing_benchmark': retrieval, 'two_pass': {'aggregate': aggregate(rows),
                 'by_split': {split: aggregate([r for r in rows if r['split']==split])
                              for split in ['development', 'evaluation']}, 'results': rows}}
    output = ROOT/'evaluation_reports'/f'SCHEMA_MEMORY_I07_BENCHMARK_{phase.upper()}.json'
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('I07_RESULT', json.dumps({'output': str(output), 'dataset_sha256': report['dataset_sha256'],
                                 'two_pass': report['two_pass']['aggregate']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['before', 'after'], required=True)
    asyncio.run(evaluate(parser.parse_args().phase))
