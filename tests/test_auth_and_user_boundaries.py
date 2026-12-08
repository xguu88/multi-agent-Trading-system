"""Security tests use explicit synthetic credentials, never legacy test auth injection."""
import asyncio
import hashlib
import importlib
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError

from models.schemas import RecommendationRequest
from services.recommendation_memory import RecommendationMemory
from tests.test_memory_adaptation import wire_pipeline, exposure
from routers.orders import get_order_agent


TOKENS = {'U001': 'synthetic-u1-' + 'a' * 40,
          'U002': 'synthetic-u2-' + 'b' * 40,
          'admin': 'synthetic-admin-' + 'c' * 40,
          'expired': 'synthetic-expired-' + 'd' * 40}


def registry():
    return [{'token_sha256': hashlib.sha256(token.encode()).hexdigest(),
             'user_id': user, 'roles': ['admin'] if user == 'admin' else ['user'],
             'expires_at': (datetime.now(timezone.utc) + timedelta(
                 days=-1 if user == 'expired' else 1)).isoformat()}
            for user, token in TOKENS.items()]


def headers(user='U001'):
    return {'Authorization': 'Bearer ' + TOKENS[user]}


@pytest.fixture
def secured(monkeypatch, isolated_recommendation_memory):
    import main
    client, profile = wire_pipeline(monkeypatch, isolated_recommendation_memory)
    # Before the fix there is no authentication module; route assertions still
    # exercise the actual missing checks, rather than failing test collection.
    try:
        auth = importlib.import_module('services.authentication')
    except ModuleNotFoundError:
        auth = None
    settings = SimpleNamespace(auth_credentials=SecretStr(json.dumps(registry())))
    if auth:
        monkeypatch.setattr(auth, 'get_settings', lambda: settings)
    calls = []
    class FakeOrder:
        async def run(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(success=True, order={'order_id': 'synthetic-order',
                'status': 'SUCCESS', 'product_id': 'A', 'quantity': 1})
    main.app.dependency_overrides[get_order_agent] = lambda: FakeOrder()
    yield client, profile, isolated_recommendation_memory, calls, settings
    main.app.dependency_overrides.pop(get_order_agent, None)


PRIVATE_CASES = [
    ('POST', '/api/v1/recommend', {'user_id': 'U001', 'scene': '手机'}),
    ('POST', '/api/v1/recommend/graph', {'user_id': 'U001', 'scene': '手机'}),
    ('POST', '/api/v1/behavior-events', {'event_id': 'test-e', 'user_id': 'U001',
        'event_type': 'view', 'product_id': 'A'}),
    ('POST', '/api/v1/feedback', {'event_id': 'test-f', 'user_id': 'U001',
        'exposure_id': 'not-an-exposure', 'kind': 'click', 'product_id': 'A'}),
    ('DELETE', '/api/v1/users/U001/sessions/s', None),
    ('DELETE', '/api/v1/users/U001/memory', None),
    ('POST', '/api/v1/orders', {'user_id': 'U001', 'product_id': 'A', 'quantity': 1}),
    ('GET', '/api/v1/metrics', None),
    ('GET', '/api/v1/experiments', None),
]


@pytest.mark.parametrize('method,path,payload', PRIVATE_CASES)
def test_missing_auth_rejected(secured, method, path, payload):
    client, _, _, orders, _ = secured
    response = client.request(method, path, **({'json': payload} if payload else {}))
    assert response.status_code == 401
    assert not orders


@pytest.mark.parametrize('method,path,payload', PRIVATE_CASES[:7])
def test_foreign_user_rejected_before_business(secured, method, path, payload):
    client, profile, _, orders, _ = secured
    response = client.request(method, path.replace('U001', 'U002'), headers=headers(),
        **({'json': {**payload, 'user_id': 'U002'}} if payload else {}))
    assert response.status_code == 403
    assert not orders and not profile.llm.calls


@pytest.mark.parametrize('user', ['expired', 'invalid'])
def test_invalid_or_expired_credential_rejected(secured, user):
    client = secured[0]
    h = headers(user) if user in TOKENS else {'Authorization': 'Bearer ' + 'z' * 50}
    assert client.post('/api/v1/recommend', headers=h,
        json={'user_id': 'U001', 'session_id': 'known-session'}).status_code == 401


def test_admin_permission_is_server_owned(secured):
    client = secured[0]
    for path in ['/api/v1/metrics', '/api/v1/experiments']:
        assert client.get(path, headers=headers()).status_code == 403
        assert client.get(path, headers=headers('admin')).status_code == 200
    assert client.delete('/api/v1/users/U002/memory', headers=headers('admin')).status_code == 403


def test_own_resources_and_both_pipelines(secured):
    client, profile, runtime, orders, _ = secured
    first = client.post('/api/v1/recommend', headers=headers(), json={'user_id': 'U001',
        'session_id': 's', 'scene': '300以内手机', 'num_items': 2})
    assert first.status_code == 200
    second = client.post('/api/v1/recommend/graph', headers=headers(), json={'user_id': 'U001',
        'session_id': 's', 'num_items': 2})
    assert second.status_code == 200 and second.json()['memory']['restored_turns'] == 1
    event = {'user_id': 'U001', 'event_id': 'own', 'event_type': 'preference', 'categories': ['摄影']}
    assert client.post('/api/v1/behavior-events', headers=headers(), json=event).json()['status'] == 'saved'
    assert client.post('/api/v1/behavior-events', headers=headers(), json=event).json()['status'] == 'duplicate'
    assert client.post('/api/v1/orders', headers={**headers(), 'Idempotency-Key': 'own-order'}, json={
        'user_id': 'U001', 'product_id': 'A', 'quantity': 1}).status_code == 200
    assert orders[0]['user_id'] == 'U001'
    assert client.delete('/api/v1/users/U001/sessions/s', headers=headers()).status_code == 200
    assert client.delete('/api/v1/users/U001/memory', headers=headers()).status_code == 200


def test_foreign_exposure_cannot_be_used_even_with_own_user_id(secured):
    client, _, runtime, _, _ = secured
    _, eid = asyncio.run(exposure(runtime.store, user='U002'))
    response = client.post('/api/v1/feedback', headers=headers(), json={'user_id': 'U001',
        'event_id': 'forged-feedback', 'exposure_id': eid, 'kind': 'click', 'product_id': 'A'})
    assert response.status_code == 409 and response.json()['detail']['error_code'] == 'INVALID_EXPOSURE'


@pytest.mark.parametrize('context', [
    {'api_key': 'SENSITIVE_CONTEXT_SENTINEL'}, {'password': 'SENSITIVE_CONTEXT_SENTINEL'},
    {'session_memory': 'forged'}, {'current_request': 'forged'},
    {'interests': ['x' * 1000]}, {'interests': [{'password': 'SENSITIVE_CONTEXT_SENTINEL'}]},
])
def test_context_has_size_type_and_allowlist_boundary(context):
    with pytest.raises(ValidationError):
        RecommendationRequest(user_id='U001', context=context)


def test_context_sensitive_fields_never_enter_prompt(secured):
    profile = secured[1]
    asyncio.run(profile.run(user_id='IDENTITY_SENTINEL', context={
        'api_key': 'SENSITIVE_CONTEXT_SENTINEL', 'interests': ['摄影'], 'current_request': '手机'}))
    prompt = profile.llm.calls[-1][-1].content
    assert 'SENSITIVE_CONTEXT_SENTINEL' not in prompt and 'IDENTITY_SENTINEL' not in prompt
    assert '摄影' in prompt


def test_query_and_identity_not_logged(secured, capsys):
    client = secured[0]
    response = client.post('/api/v1/recommend', headers=headers(),
        json={'user_id': 'U001', 'scene': '300以内手机 QUERY_LOG_SENTINEL'})
    assert response.status_code == 200
    logs = capsys.readouterr().out
    assert 'QUERY_LOG_SENTINEL' not in logs and 'user_id=' not in logs


def test_external_order_error_not_exposed(secured):
    import main
    class BadOrder:
        async def run(self, **kwargs):
            return SimpleNamespace(success=False, order=None, error='INTERNAL_SECRET_SENTINEL')
    main.app.dependency_overrides[get_order_agent] = lambda: BadOrder()
    response = secured[0].post('/api/v1/orders', headers={**headers(), 'Idempotency-Key': 'bad-order'},
        json={'user_id': 'U001', 'product_id': 'A', 'quantity': 1})
    assert response.status_code == 503 and 'INTERNAL_SECRET_SENTINEL' not in response.text


@pytest.mark.parametrize('raw,code', [
    ('[]', 'AUTH_NOT_CONFIGURED'), ('not-json', 'AUTH_CONFIGURATION_INVALID'),
    ('{}', 'AUTH_CONFIGURATION_INVALID'),
    (json.dumps([{'token_sha256': 'a' * 64, 'user_id': 'U001', 'roles': ['user']}]), 'AUTH_CONFIGURATION_INVALID'),
    (json.dumps([{'token_sha256': 'a' * 64, 'user_id': 'U001', 'roles': ['user'],
        'expires_at': '2030-01-01T00:00:00'}]), 'AUTH_CONFIGURATION_INVALID'),
])
def test_registry_is_fail_closed(secured, raw, code):
    secured[4].auth_credentials = SecretStr(raw)
    response = secured[0].post('/api/v1/recommend', headers=headers(), json={'user_id': 'U001'})
    assert response.status_code == 503 and response.json()['detail']['error_code'] == code
    assert not secured[1].llm.calls


@pytest.mark.parametrize('authorization', [
    'Basic ' + TOKENS['U001'], 'Bearer short', 'Bearer ' + 'x' * 513,
    'Bearer ' + 'x' * 43 + ' space', 'Bearer unsigned.jwt.' + 'x' * 45,
])
def test_bad_auth_format_is_not_identity(secured, authorization):
    response = secured[0].post('/api/v1/recommend', headers={'Authorization': authorization},
        json={'user_id': 'U001', 'session_id': 's', 'context': {}})
    assert response.status_code == 401 and response.headers['www-authenticate'] == 'Bearer'


def test_client_admin_claim_cannot_elevate(secured):
    client = secured[0]
    response = client.get('/api/v1/metrics', headers={**headers(), 'X-Admin': 'true',
        'X-User-ID': 'admin'}, params={'admin': True, 'auth_enabled': False})
    assert response.status_code == 403
    response = client.post('/api/v1/recommend', headers=headers(), json={'user_id': 'U001',
        'context': {'roles': ['admin'], 'auth_enabled': False}})
    assert response.status_code == 422


def test_openapi_matches_protected_routes_and_public_health(secured):
    client = secured[0]
    spec = client.get('/openapi.json').json()
    assert spec['components']['securitySchemes']['OperatorBearer'] == {
        'type': 'http', 'description': 'Operator-issued opaque credential; subject and roles are server configured.',
        'scheme': 'bearer'}
    for method, path, _ in PRIVATE_CASES:
        template = path.replace('U001', '{user_id}').replace('/sessions/s', '/sessions/{session_id}')
        assert spec['paths'][template][method.lower()]['security'] == [{'OperatorBearer': []}]
    assert 'security' not in spec['paths']['/health']['get']
    assert client.get('/health').json() == {'status': 'healthy'}
    assert client.get('/docs').status_code == 200
    context_schema = spec['components']['schemas']['RecommendationRequest']['properties']['context']
    assert context_schema['additionalProperties'] is False
    assert set(context_schema['properties']) == {'preferred_categories', 'preferred_brands',
        'interests', 'style', 'occasion', 'price_range'}
    assert context_schema['properties']['interests']['maxItems'] == 16
    path = '/api/v1/experiments/rec_strategy/outcome'
    assert client.post(path, params={'group': 'control', 'success': True}).status_code == 401
    assert client.post(path, headers=headers(), params={'group': 'control', 'success': True}).status_code == 403
    assert client.post(path, headers=headers('admin'), params={'group': 'control', 'success': True}).status_code == 410


def test_unauthorized_clear_preserves_foreign_history(secured):
    from models.memory_schemas import BehaviorEvent
    client, _, runtime, _, _ = secured
    async def seed():
        await runtime.store.record_event(BehaviorEvent(event_id='foreign', user_id='U002',
            event_type='preference', categories=['摄影']))
        await runtime.store.save_session('U002', 's', '1200以内存储', [])
    asyncio.run(seed())
    for suffix in ['/memory', '/sessions/s']:
        assert client.delete('/api/v1/users/U002' + suffix, headers=headers()).status_code == 403
    assert asyncio.run(runtime.store.features('U002'))['explicit_preferences']['categories'] == ['摄影']
    assert asyncio.run(runtime.store.restore_session('U002', 's'))[-1]['need'] == '1200以内存储'


def test_valid_feedback_still_updates_once(secured):
    client, _, runtime, _, _ = secured
    _, eid = asyncio.run(exposure(runtime.store, user='U001'))
    payload = {'user_id': 'U001', 'event_id': 'own-feedback', 'exposure_id': eid,
               'kind': 'click', 'product_id': 'A'}
    first = client.post('/api/v1/feedback', headers=headers(), json=payload)
    second = client.post('/api/v1/feedback', headers=headers(), json=payload)
    assert first.json()['status'] == 'updated' and second.json()['status'] == 'duplicate'


def test_current_full_query_and_allowed_context_reach_both_prompts(secured):
    client, profile, _, _, _ = secured
    query = '需求' * 990 + '300以内手机'
    for path in ['/api/v1/recommend', '/api/v1/recommend/graph']:
        response = client.post(path, headers=headers(), json={'user_id': 'U001', 'scene': query,
            'context': {'interests': ['摄影'], 'price_range': [0, 300]}, 'num_items': 2})
        assert response.status_code == 200
        behavior = json.loads(profile.llm.calls[-1][-1].content.split('行为数据: ', 1)[1])
        assert behavior['current_request'] == query and 'user_id' not in behavior
        assert json.loads(behavior['client_reported_context'])['interests'] == ['摄影']


def test_validation_response_does_not_echo_sensitive_input(secured):
    response = secured[0].post('/api/v1/recommend', headers=headers(), json={'user_id': 'U001',
        'context': {'api_key': 'REJECTED_SECRET_SENTINEL'}})
    assert response.status_code == 422 and 'REJECTED_SECRET_SENTINEL' not in response.text


def test_base_agent_error_logging_retains_type_not_values(capsys):
    from agents.base_agent import BaseAgent
    class BadAgent(BaseAgent):
        async def _execute(self, **kw):
            raise RuntimeError('EXCEPTION_SECRET_SENTINEL')
    result = asyncio.run(BadAgent('synthetic', max_retries=1).run())
    assert not result.success and result.error_code == 'INTERNAL_ERROR'
    log = capsys.readouterr().out
    assert 'RuntimeError' in log and 'EXCEPTION_SECRET_SENTINEL' not in log


def test_mcp_error_logging_does_not_echo_arguments(monkeypatch, capsys):
    from services.mcp_client import MCPClient
    client = MCPClient(timeout=1)
    class Queue:
        def put_nowait(self, request):
            request.future.set_exception(RuntimeError('MCP_SECRET_SENTINEL'))
    async def ready():
        client._bind_loop()
        client._queue = Queue()
        return True
    monkeypatch.setattr(client, 'start', ready)
    assert asyncio.run(client.call_tool('health_check', {})) is None
    assert 'MCP_SECRET_SENTINEL' not in capsys.readouterr().out


def test_unknown_program_error_is_safe_500_not_fake_success(secured, monkeypatch, capsys):
    import main
    async def broken(request):
        raise RuntimeError('SERVER_SECRET_SENTINEL')
    monkeypatch.setattr(main.supervisor, 'recommend', broken)
    response = TestClient(main.app, raise_server_exceptions=False).post('/api/v1/recommend',
        headers=headers(), json={'user_id': 'U001'})
    assert response.status_code == 500 and response.json()['detail']['error_code'] == 'INTERNAL_ERROR'
    logs = capsys.readouterr().out
    assert 'RuntimeError' in logs and 'frames' in logs and 'SERVER_SECRET_SENTINEL' not in logs


def test_default_settings_contain_no_deployable_credentials():
    import ast
    from pathlib import Path
    from config.settings import Settings
    settings = Settings(_env_file=None, llm_api_key='', auth_credentials='[]')
    assert settings.auth_credentials.get_secret_value() == '[]'
    assert settings.llm_api_key == ''
    settings.llm_api_key = 'SETTINGS_SECRET_SENTINEL'
    assert 'SETTINGS_SECRET_SENTINEL' not in repr(settings)
    tree = ast.parse(Path('config/settings.py').read_text(encoding='utf-8'))
    literals = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    assert not any(v.startswith('sk-') and len(v) > 20 for v in literals)
    lines = Path('.env.example').read_text(encoding='utf-8').splitlines()
    assert next(line for line in lines if line.startswith('ECOM_LLM_API_KEY=')) == 'ECOM_LLM_API_KEY='


@pytest.mark.parametrize('uri', [
    '/api/v1/users/IDENTITY_SENTINEL/memory?token=URL_SECRET_SENTINEL',
    '/api/v1/users/IDENTITY_SENTINEL/sessions/SESSION_SENTINEL',
    '/api/v1/recommend?scene=QUERY_LOG_SENTINEL',
    '/unknown/URL_SECRET_SENTINEL',
])
def test_uvicorn_access_log_masks_private_identifiers_and_query(uri):
    import logging
    from services.security_logging import install_transport_log_boundaries
    install_transport_log_boundaries()
    logger = logging.getLogger('uvicorn.access')
    record = logging.LogRecord(logger.name, logging.INFO, '', 1, '%s %s %s %s %s',
        ('CLIENT_SENTINEL', 'DELETE', uri, '1.1', 403), None)
    assert logger.filter(record)
    formatted = record.getMessage()
    assert all(x not in formatted for x in ['IDENTITY_SENTINEL', 'URL_SECRET_SENTINEL',
        'SESSION_SENTINEL', 'QUERY_LOG_SENTINEL', 'CLIENT_SENTINEL'])


def test_uvicorn_server_traceback_does_not_reintroduce_error_values():
    import logging
    from services.security_logging import install_transport_log_boundaries
    install_transport_log_boundaries()
    logger = logging.getLogger('uvicorn.error')
    error = RuntimeError('SERVER_SECRET_SENTINEL')
    record = logging.LogRecord(logger.name, logging.ERROR, '', 1, 'ASGI exception', (),
        (RuntimeError, error, None))
    assert logger.filter(record)
    assert 'RuntimeError' in record.getMessage()
    assert 'SERVER_SECRET_SENTINEL' not in logging.Formatter().format(record)


def test_runtime_log_calls_do_not_publish_raw_errors_or_request_identity():
    import ast
    from pathlib import Path
    # Includes Redis/repository error branches: only log metadata changed there,
    # never retries, connections, SQL, stock or cache behavior.
    paths = [Path('main.py')]
    for directory in ('agents', 'services', 'routers', 'orchestrator'):
        paths.extend(Path(directory).glob('*.py'))
    for path in paths:
        tree = ast.parse(path.read_text(encoding='utf-8-sig'))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            log_call = (isinstance(node.func, ast.Attribute) and
                node.func.attr in {'info', 'warning', 'error', 'exception', 'debug'})
            if not log_call:
                continue
            for keyword in node.keywords:
                assert keyword.arg not in {'user_id', 'scene', 'context', 'prompt', 'messages'}, (path, node.lineno)
                assert not (keyword.arg == 'error' and isinstance(keyword.value, ast.Call)
                    and isinstance(keyword.value.func, ast.Name) and keyword.value.func.id == 'str'), (path, node.lineno)
