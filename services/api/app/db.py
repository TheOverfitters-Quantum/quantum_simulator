"""Kalıcı veri katmanı — HLD 3.5.1: PostgreSQL, tek doğru veri kaynağı.

Şema Alembic migration'larıyla yönetilir (HLD 3.8.1 Cold Start); bkz.
services/api/alembic. Modeller taşınabilir tipler kullanır (Uuid, JSON), böylece
testler SQLite üzerinde, üretim PostgreSQL üzerinde aynı şemayla çalışır.
"""
import os

from sqlalchemy import JSON, create_engine
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import declarative_base, sessionmaker

DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql://quant:quant@postgres:5432/quant"
)

# PostgreSQL'de JSONB, diğer veritabanlarında (testlerde SQLite) düz JSON.
JSONType = JSON().with_variant(JSONB(), "postgresql")

Base = declarative_base()
_engine = None
_SessionLocal = None


def get_engine():
    """Motor ilk ihtiyaçta kurulur; import anında veritabanına bağlanılmaz."""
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
