"""Keep new persistence and subprocess defaults away from the real database."""
import asyncio
from pathlib import Path
import shutil
import uuid
import warnings
import os

import pytest

# Never resolve a paid credential in this pytest process or spawned fake MCP.
os.environ["ECOM_LLM_API_KEY"] = "synthetic-offline-test-only"

from config.settings import Settings
from services.memory_store import MemoryStore
from services.recommendation_memory import RecommendationMemory
import services.recommendation_memory as memory_module


@pytest.fixture
def tmp_path():
    # Python 3.12/pytest's mode=0700 directories are inaccessible to this Windows
    # sandbox token. Normal inherited workspace ACLs work; no system ACL changes.
    root = (Path(__file__).resolve().parents[1] / '.test_runs').resolve()
    root.mkdir(exist_ok=True)
    path = root / ('isolated-' + uuid.uuid4().hex)
    path.mkdir(mode=0o777)
    yield path
    assert path.resolve().parent == root and path.name.startswith('isolated-')
    try:
        shutil.rmtree(path)
    except PermissionError:
        # Chroma holds mmap handles until process exit on Windows. As with
        # pytest's normal retained tmp dirs, leave only this isolated test path.
        warnings.warn('Isolated Chroma test files retained until process exit', RuntimeWarning)


@pytest.fixture(autouse=True)
def isolated_recommendation_memory(tmp_path, monkeypatch):
    url = "sqlite+aiosqlite:///" + (tmp_path / "memory.sqlite").as_posix()
    settings = Settings(_env_file=None, database_url=url)
    store = MemoryStore(url, settings=settings)
    runtime = RecommendationMemory(store)
    monkeypatch.setattr(memory_module, "_shared_runtime", runtime)
    # A spawned MCP process must not resolve the real .env database either.
    monkeypatch.setenv("ECOM_DATABASE_URL", url)
    yield runtime
    asyncio.run(store.close())


@pytest.fixture(autouse=True)
def legacy_http_test_credentials(request, monkeypatch):
    """Explicit test-only adapter for pre-auth business regressions.

    Provision synthetic credentials for each intended test actor. All requests
    still pass the real verifier; security tests bypass this adapter entirely.
    This fixture is not imported by production, and no request flag disables auth.
    """
    if request.module.__name__.endswith(("test_auth_and_user_boundaries", "test_order_timeout_idempotency")):
        return
    import hashlib
    import json
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace
    from urllib.parse import unquote, urlsplit
    from fastapi.testclient import TestClient
    from pydantic import SecretStr
    import services.authentication as auth
    records = {}
    config = SimpleNamespace(auth_credentials=SecretStr("[]"))
    monkeypatch.setattr(auth, "get_settings", lambda: config)
    original = TestClient.request

    def authenticated_request(self, method, url, **kwargs):
        path = urlsplit(str(url)).path
        if path.startswith("/api/v1/") and not (kwargs.get("headers") or {}).get("Authorization"):
            payload = kwargs.get("json") or {}
            user = payload.get("user_id") if isinstance(payload, dict) else None
            if "/users/" in path:
                user = unquote(path.split("/users/", 1)[1].split("/", 1)[0])
            admin = path.startswith(("/api/v1/metrics", "/api/v1/experiments"))
            user = user or "synthetic-test-user"
            token = hashlib.sha256(("test-only:" + user + str(admin)).encode()).hexdigest()
            records[token] = {"token_sha256": hashlib.sha256(token.encode()).hexdigest(),
                "user_id": user, "roles": ["admin"] if admin else ["user"],
                "expires_at": (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()}
            config.auth_credentials = SecretStr(json.dumps(list(records.values())))
            kwargs["headers"] = {**(kwargs.get("headers") or {}), "Authorization": "Bearer " + token}
        return original(self, method, url, **kwargs)
    monkeypatch.setattr(TestClient, "request", authenticated_request)
