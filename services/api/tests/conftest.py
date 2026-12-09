"""API testleri: geçici SQLite veritabanı, şema Alembic migration'larıyla kurulur.

Böylece her test koşusu migration'ların modellerle uyumlu olduğunu da doğrular.
PostgreSQL'e özgü davranış (JSONB, UUID) burada test edilmez.
"""
import os
from pathlib import Path

os.environ.setdefault("API_SECRET_KEY", "test-secret-key-0123456789abcdef-0123456789")

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db import get_db
from app.jobs import JobQueue, get_queue, get_store
from quant_core.storage import LocalObjectStore
from app.main import app

API_DIR = Path(__file__).resolve().parents[1]


def run_migrations(url: str) -> None:
    cfg = Config(str(API_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(API_DIR / "alembic"))
    cfg.cmd_opts = type("Opts", (), {"x": [f"url={url}"]})()
    command.upgrade(cfg, "head")


@pytest.fixture()
def db_url(tmp_path) -> str:
    url = f"sqlite:///{tmp_path / 'test.db'}"
    run_migrations(url)
    return url


@pytest.fixture()
def session_factory(db_url):
    engine = create_engine(db_url)
    yield sessionmaker(bind=engine, autoflush=False, autocommit=False)
    engine.dispose()


@pytest.fixture()
def queue():
    import fakeredis

    return JobQueue(fakeredis.FakeRedis(decode_responses=True))


@pytest.fixture()
def store(tmp_path):
    return LocalObjectStore(tmp_path / "objects")


TEST_PASSWORD = "correct horse battery"


def add_user(session_factory, email: str, role: str = "user", password: str = TEST_PASSWORD) -> str:
    from app import auth, models

    with session_factory() as db:
        user = models.User(email=auth.normalise_email(email), password_hash=auth.hash_password(password), role=role,
                           is_active=True, token_version=0, failed_logins=0)
        db.add(user)
        db.commit()
        return user.id


@pytest.fixture()
def app_overrides(session_factory, queue, store):
    def _get_db():
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _get_db
    app.dependency_overrides[get_queue] = lambda: queue
    app.dependency_overrides[get_store] = lambda: store
    yield
    app.dependency_overrides.clear()


@pytest.fixture()
def anon(app_overrides):
    """A client with no token."""
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def login(app_overrides, session_factory):
    """``login(role)`` creates a user and returns a client signed in as them
    (``client.user_id`` holds the id)."""
    clients = []

    def _login(role: str = "user", email: str | None = None) -> TestClient:
        email = email or f"{role}-{len(clients)}@example.org"
        user_id = add_user(session_factory, email, role)
        c = TestClient(app)
        token = c.post("/auth/login", json={"email": email, "password": TEST_PASSWORD}).json()["access_token"]
        c.headers["Authorization"] = f"Bearer {token}"
        c.user_id = user_id
        clients.append(c)
        return c

    yield _login
    for c in clients:
        c.close()


@pytest.fixture()
def client(login):
    """The default test client: a model manager (may write the registry, sees only its own jobs)."""
    return login("model_manager")
