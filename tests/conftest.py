"""Shared setup for the tests.

The tests never call the LLM and never load the embedding model or ChromaDB:
before the app is imported, the two RAG modules are replaced by a small fake
(see fake_rag.py; replacing a part with a fake is called mocking), so the tests
are fast, free and work on a fresh clone. Users go to a temporary database, so
the real users.db is not touched.
"""
import os
import tempfile

import pytest

import fake_rag

# environment: must be set before anything from app/ is imported
_tmp_dir = tempfile.mkdtemp()
os.environ["USERS_DB_URL"] = f"sqlite:///{_tmp_dir}/test_users.db"
# The tests sign tokens with their own secret (set before .env is read, so .env does not override it).
os.environ.setdefault("JWT_SECRET", "test-secret-" + "x" * 40)

fake_rag.install()


@pytest.fixture(scope="session", autouse=True)
def users_db():
    """Create the temporary users table with the demo users, once for the whole run."""
    from app.db import init_db

    init_db()


@pytest.fixture(scope="session")
def client():
    """The real FastAPI app (with the fake RAG), called in-process: no server needed."""
    from fastapi.testclient import TestClient

    from app.main import app   # imported here, after the fakes are in place

    return TestClient(app)


@pytest.fixture
def fake_calls():
    """The calls the fake answer() received, emptied before each test."""
    fake_rag.calls.clear()
    return fake_rag.calls


@pytest.fixture
def token(client):
    """token("emp1") logs a demo user in and returns the access token."""
    def _login(username):
        password = fake_rag.DEMO[username][0]
        r = client.post("/login", json={"username": username, "password": password})
        assert r.status_code == 200, r.text
        return r.json()["access_token"]
    return _login
