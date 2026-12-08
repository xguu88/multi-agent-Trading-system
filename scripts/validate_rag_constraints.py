"""Run original 70 queries through REAL MCP semantic retrieval, without changing fixtures."""
import asyncio
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agents.product_rec_agent import ProductRecAgent
from services.mcp_client import get_shared_mcp_client, close_shared_mcp_client
from evaluation.evaluators.recommendation_benchmark_evaluator import constraints_pass


async def main():
    client = get_shared_mcp_client()
    try:
        for _ in range(90):
            response = await client.call_tool('semantic_search_products', {'query': '手机', 'top_k': 18})
            if response and response.get('hits'): break
            await asyncio.sleep(1)
        else: raise RuntimeError('Semantic MCP not ready')
        cases = json.loads((ROOT/'evaluation/datasets/recommendation_benchmark.json').read_text(encoding='utf-8'))['cases']
        agent = ProductRecAgent()
        records = []
        for case in cases:
            result = await agent.run(query=case['query'], num_items=5)
            valid = (result.success and all(constraints_pass(p, case['hard_constraints']) for p in result.products)
                     and bool(result.data.get('no_matching_products')) == case['expected_no_match']
                     and bool(result.data.get('rag_used')))
            records.append({'id': case['id'], 'passed': valid, 'rag_used': result.data.get('rag_used'),
                            'products': [p.product_id for p in result.products]})
        output = {'count': len(records), 'passed': sum(r['passed'] for r in records), 'records': records}
        (ROOT/'evaluation_reports/rag_live_constraints.json').write_text(json.dumps(output, indent=2), encoding='utf-8')
        print(output['count'], output['passed'])
    finally:
        await close_shared_mcp_client()


if __name__ == '__main__':
    asyncio.run(main())
