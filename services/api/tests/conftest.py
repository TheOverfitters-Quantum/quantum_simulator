"""API testleri: geçici SQLite veritabanı, şema Alembic migration'larıyla kurulur.

Böylece her test koşusu migration'ların modellerle uyumlu olduğunu da doğrular.
PostgreSQL'e özgü davranış (JSONB, UUID) burada test edilmez.
"""
from pathlib import Path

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


@pytest.fixture()
def client(session_factory, queue, store):
    def _get_db():
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _get_db
    app.dependency_overrides[get_queue] = lambda: queue
    app.dependency_overrides[get_store] = lambda: store
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()
