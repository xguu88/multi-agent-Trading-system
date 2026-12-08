"""Offline demo uses existing Query/Planner/Graph and only synthetic ports."""
import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from models.schemas import AgentResult
from scripts.run_workflow_demo import run_demo, offline_dependencies, main


def demo(message, **overrides):
    deps = offline_dependencies()
    deps.update(overrides)
    return asyncio.run(run_demo(message, **deps))


def test_phone_budget_complete_chain():
    output = demo('旅行拍照手机，预算5000以内')
    assert output['status'] == 'success'
    assert output['trace']['intent']['categories'] == ['手机']
    assert output['trace']['intent']['price_max'] == 5000
    assert output['trace']['execution_plan']
    assert output['trace']['completed_steps'] == [
        'PRODUCT_RETRIEVAL', 'INVENTORY_CHECK', 'MARKETING_GENERATION']
    assert [n['node'] for n in output['trace']['nodes']] == [
        'QUERY', 'PLANNER', 'PRODUCT_RETRIEVAL', 'INVENTORY_CHECK', 'MARKETING_GENERATION']
    assert all(n['status'] == 'SUCCESS' for n in output['trace']['nodes'])
    assert all(p['category'] == '手机' and p['price'] <= 5000 for p in output['response']['products'])
    assert output['response']['marketing']
    assert all(s['status'] == 'degraded_in_stock' and s['source'] == 'product_stock'
               for s in output['response']['inventory_status'].values())


def test_brand_exclusion():
    output = demo('不要Apple，预算5000以内手机')
    assert output['status'] == 'success'
    assert output['trace']['intent']['excluded_brands'] == ['Apple']
    assert output['response']['products']
    assert all(p['brand'] != 'Apple' for p in output['response']['products'])


def test_multiple_categories():
    output = demo('推荐手机和耳机')
    assert set(output['trace']['intent']['categories']) == {'手机', '耳机'}
    assert {p['category'] for p in output['response']['products']} == {'手机', '耳机'}


def test_clarification_never_executes_business_nodes():
    forbidden = AsyncMock(side_effect=AssertionError('Business must not run'))
    port = type('Port', (), {'run': forbidden})()
    output = demo('手机和耳机各一个，总预算5000',
                  product_agent=port, inventory_agent=port, marketing_agent=port)
    assert output['status'] == 'clarification' and not output['success']
    assert output['clarification_question']
    assert output['trace']['intent']['needs_clarification']
    assert output['trace']['execution_plan'] is None and output['response'] is None
    forbidden.assert_not_awaited()


@pytest.mark.parametrize('key,role', [('product_agent','product_rec'),
    ('inventory_agent','inventory'), ('marketing_agent','marketing_copy')])
def test_agent_failure_is_explicit(key, role):
    port = type('Port', (), {})()
    port.run = AsyncMock(return_value=AgentResult(agent_name=role, success=False,
                                                 error_code='SYNTHETIC_AGENT_FAILED'))
    output = demo('拍照手机预算5000以内', **{key: port})
    assert output['status'] == 'failure' and output['error_code'] == 'AGENT_ERROR'
    assert output['response'] is None
    assert output['trace']['nodes'][-1]['status'] == 'FAILED'
    port.run.assert_awaited_once()


def test_planner_failure():
    port = type('Port', (), {})()
    port.run = AsyncMock(return_value=AgentResult(agent_name='planner', success=False,
                                                 error_code='PLAN_GENERATION_FAILED'))
    output = demo('推荐手机', planner_agent=port)
    assert output['error_code'] == 'PLANNER_ERROR'
    assert len(output['trace']['nodes']) == 2


def test_query_agent_failure():
    port = type('Port', (), {})()
    port.run = AsyncMock(return_value=AgentResult(agent_name='user_query', success=False,
                                                 error_code='QUERY_PARSE_FAILED'))
    output = demo('推荐手机', query_agent=port)
    assert output['error_code'] == 'QUERY_ERROR' and output['response'] is None
    assert len(output['trace']['nodes']) == 1


def test_graph_failure_does_not_expose_exception_text(monkeypatch):
    import scripts.run_workflow_demo as module
    class BrokenGraph:
        def __init__(self, **kwargs): pass
        async def execute(self, *args, **kwargs):
            raise RuntimeError('PRIVATE_GRAPH_SENTINEL')
    monkeypatch.setattr(module, 'QueryGraphExecutor', BrokenGraph)
    output = demo('推荐手机')
    assert output['error_code'] == 'WORKFLOW_ERROR'
    assert 'PRIVATE_GRAPH_SENTINEL' not in json.dumps(output)


def test_demo_does_not_use_storage_or_llm(monkeypatch):
    import sqlite3
    import redis
    import redis.asyncio
    from langchain_openai import ChatOpenAI
    def denied(*args, **kwargs): pytest.fail('Real service prohibited')
    async def denied_async(*args, **kwargs): pytest.fail('Real service prohibited')
    with monkeypatch.context() as guard:
        guard.setattr(sqlite3, 'connect', denied)
        guard.setattr(redis.Redis, 'execute_command', denied)
        guard.setattr(redis.asyncio.Redis, 'execute_command', denied_async)
        guard.setattr(ChatOpenAI, 'ainvoke', denied_async)
        assert demo('推荐手机')['status'] == 'success'


@pytest.mark.parametrize('message', ['', ' ', 'x' * 2001])
def test_invalid_input_stops_before_agents(message):
    output = demo(message)
    assert output['error_code'] == 'QUERY_ERROR' and output['trace']['nodes'] == []


def test_empty_products_is_valid_empty_response():
    output = demo('手机预算10以内')
    assert output['status'] == 'success' and output['response']['products'] == []
    assert output['response']['marketing'] == []


def test_cli_success_output(capsys):
    assert main(['--query', '推荐手机', '--top-k', '1']) == 0
    text = capsys.readouterr().out
    # Existing BaseAgent logs may precede the demo JSON; parse final document.
    output = json.loads(text[text.index('{\n  "mode"'):])
    assert output['business_evidence'] == 'synthetic_offline_fixtures_only'
    assert len(output['response']['products']) == 1


def test_cli_clarification_exit_code(capsys):
    assert main(['--query', '手机和耳机各一个，总预算5000']) == 2
    assert 'clarification_question' in capsys.readouterr().out


def test_cli_failure_exit_code(capsys):
    assert main(['--query', ' ']) == 1
    assert 'QUERY_ERROR' in capsys.readouterr().out


def test_run_demo_has_no_storage_or_business_agent_imports():
    import ast
    from pathlib import Path
    tree = ast.parse(Path('scripts/run_workflow_demo.py').read_text(encoding='utf-8'))
    forbidden = ('redis', 'sqlalchemy', 'services.memory', 'services.order', 'services.mcp',
                 'agents.product_rec_agent', 'agents.inventory_agent', 'agents.marketing_copy_agent')
    assert not any(isinstance(n, ast.ImportFrom) and n.module and n.module.startswith(forbidden)
                   for n in ast.walk(tree))
