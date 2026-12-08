"""Real persistent MCP and paired HTTP E2E validation, no order writes."""
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agents.product_rec_agent import ProductRecAgent
from services.mcp_client import get_shared_mcp_client, close_shared_mcp_client
from scripts.run_rag_benchmark import summary
from config import get_settings


async def main():
    client = get_shared_mcp_client()
    start = time.perf_counter()
    ready = None
    for _ in range(90):
        ready = await client.call_tool('semantic_search_products', {'query': '拍娃', 'top_k': 5})
        if ready and ready.get('hits'): break
        await asyncio.sleep(1)
    if not ready or not ready.get('hits'):
        raise RuntimeError('Real MCP semantic search never became ready')
    output = {'mcp_warmup_ms': (time.perf_counter()-start)*1000, 'mcp_real_hits': ready['hits'], 'agent': {}}
    settings = get_settings()
    previous = settings.rag_enabled
    try:
        agent = ProductRecAgent()
        for enabled in [False, True]:
            settings.rag_enabled = enabled
            records = []
            for _ in range(20):
                result = await agent.run(query='5000以内拍娃用的手机', num_items=3)
                records.append({'latency_ms': result.latency_ms, 'success': result.success,
                                'rag_used': result.data.get('rag_used'),
                                'ids': [p.product_id for p in result.products]})
            output['agent'][str(enabled)] = {'records': records, 'latency': summary([r['latency_ms'] for r in records])}
    finally:
        settings.rag_enabled = previous
        await close_shared_mcp_client()
    output['http'] = {}
    for enabled in [False, True]:
        env = dict(os.environ, ECOM_RAG_ENABLED=str(enabled).lower())
        with (ROOT/f'evaluation_reports/rag_http_{enabled}.log').open('w', encoding='utf-8') as log:
            process = subprocess.Popen([sys.executable, '-m', 'uvicorn', 'main:app', '--host', '127.0.0.1', '--port', '8000'],
                                       cwd=ROOT, env=env, stdout=log, stderr=log,
                                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            try:
                async with httpx.AsyncClient(base_url='http://127.0.0.1:8000', timeout=45) as http:
                    for _ in range(60):
                        if process.poll() is not None: raise RuntimeError('Owned API process exited')
                        try:
                            if (await http.get('/health')).status_code == 200: break
                        except httpx.HTTPError: pass
                        await asyncio.sleep(1)
                    records = []
                    for index in range(23):
                        start = time.perf_counter()
                        response = await http.post('/api/v1/recommend', json={'user_id': 'rag-benchmark', 'scene': '5000以内拍娃用的手机', 'num_items': 3})
                        elapsed = (time.perf_counter()-start)*1000
                        body = response.json()
                        agents = body.get('agent_results', {})
                        record = {'latency_ms': elapsed, 'http_status': response.status_code,
                            'success': response.status_code == 200 and bool(body.get('products')) and bool(agents) and all(a.get('success') for a in agents.values()),
                            'rag_used': agents.get('product_rec', {}).get('data', {}).get('rag_used')}
                        if index >= 3: records.append(record)
                        if index == 2 and enabled:
                            # Readiness is observed, not inferred from a fixed sleep.
                            for _ in range(60):
                                warm = await http.post('/api/v1/recommend', json={'user_id': 'rag-warmup', 'scene': '5000以内拍娃用的手机', 'num_items': 3})
                                if warm.json().get('agent_results', {}).get('product_rec', {}).get('data', {}).get('rag_used'):
                                    break
                                await asyncio.sleep(1)
                            else:
                                raise RuntimeError('HTTP RAG warmup never completed')
                    output['http'][str(enabled)] = {'records': records, 'latency': summary([r['latency_ms'] for r in records]),
                         'success_count': sum(r['success'] for r in records), 'rag_used_count': sum(bool(r['rag_used']) for r in records)}
            finally:
                process.terminate()
                await asyncio.to_thread(process.wait, 15)
        (ROOT/'evaluation_reports/rag_runtime_verified_results.json').write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({key: value for key,value in output.items() if key not in ['agent','http']}, ensure_ascii=False))


if __name__ == '__main__':
    asyncio.run(main())
