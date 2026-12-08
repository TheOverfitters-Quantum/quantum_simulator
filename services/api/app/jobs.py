"""Job queue and object store as FastAPI dependencies (SS-10, SS-11).

The queue is a Redis list that carries job ids only; the database row is the truth.
If a push fails the job stays ``queued`` with no ``enqueued_at`` and a worker's reaper
pushes it again, so the API does not fail a request because Redis blinked.
"""
import logging
import os
from datetime import datetime, timezone
from functools import lru_cache

from quant_core.storage import ObjectStore, open_store

logger = logging.getLogger(__name__)

# Same name in services/worker/app/jobs/queue.py.
SIMULATION_QUEUE = "jobs:simulation"
REDIS_URL = os.environ.get("REDIS_URL", "redis://redis:6379/0")


class JobQueue:
    def __init__(self, client, name: str = SIMULATION_QUEUE):
        self.client = client
        self.name = name

    def push(self, job_id: str) -> bool:
        try:
            self.client.lpush(self.name, job_id)
            return True
        except Exception:  # noqa: BLE001 — any Redis failure: the reaper will retry
            logger.warning("could not enqueue job %s; left for the reaper", job_id)
            return False

    def ping(self) -> bool:
        try:
            return bool(self.client.ping())
        except Exception:  # noqa: BLE001
            return False


@lru_cache(maxsize=1)
def _default_queue() -> JobQueue:
    import redis

    return JobQueue(redis.Redis.from_url(REDIS_URL, socket_timeout=2, socket_connect_timeout=2))


def get_queue() -> JobQueue:
    return _default_queue()


@lru_cache(maxsize=1)
def _default_store() -> ObjectStore:
    return open_store()


def get_store() -> ObjectStore:
    return _default_store()


def now() -> datetime:
    return datetime.now(timezone.utc)
