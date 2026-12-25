"""Persistent data layer — HLD 3.5.1: PostgreSQL, the single source of truth.

The schema is managed with Alembic migrations (HLD 3.8.1 Cold Start); see
services/api/alembic. Models use portable types (Uuid, JSON), so tests run on SQLite
and production on PostgreSQL with the same schema.
"""
import os

from sqlalchemy import JSON, create_engine
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import declarative_base, sessionmaker

DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql://app:app@postgres:5432/app"
)

# JSONB on PostgreSQL, plain JSON on other databases (SQLite in tests).
JSONType = JSON().with_variant(JSONB(), "postgresql")

Base = declarative_base()
_engine = None
_SessionLocal = None


def get_engine():
    """The engine is created on first use; importing does not connect to the database."""
    global _engine, _SessionLocal
    if _engine is None:
        _engine = create_engine(DATABASE_URL, pool_pre_ping=True)
        _SessionLocal = sessionmaker(bind=_engine, autoflush=False, autocommit=False)
    return _engine


def get_db():
    get_engine()
    db = _SessionLocal()
    try:
        yield db
    finally:
        db.close()
