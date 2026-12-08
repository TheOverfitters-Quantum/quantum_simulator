"""Worker — SS-06 (ideal/baseline simulation) over the job queue (SS-10).

Takes job ids from Redis, claims them in PostgreSQL, keeps a lease alive with a
heartbeat and writes distributions to the object store (see app/jobs/runner.py).
ML inference and report jobs will use the same loop (Faz 4).

Environment: DATABASE_URL, REDIS_URL, OBJECT_STORE_* (or OBJECT_STORE_DIR),
WORKER_LEASE_SECONDS (60), WORKER_HEARTBEAT_SECONDS (15).
"""
import logging
import os
import signal
import threading
from datetime import timedelta


def build_worker():
    import redis
    from sqlalchemy import create_engine

    from quant_core.storage import open_store

    from app.jobs.queue import JobQueue
    from app.jobs.runner import Worker
    from app.jobs.store import JobStore

    engine = create_engine(os.environ.get("DATABASE_URL", "postgresql://app:app@postgres:5432/app"),
                           pool_pre_ping=True)
    # Reads may wait for BRPOP's own 5 s timeout; anything much longer is a dead link.
    client = redis.Redis.from_url(os.environ.get("REDIS_URL", "redis://redis:6379/0"),
                                  socket_timeout=15, socket_connect_timeout=5, health_check_interval=30)
    return Worker(
        JobStore(engine), JobQueue(client), open_store(),
        lease=timedelta(seconds=float(os.environ.get("WORKER_LEASE_SECONDS", 60))),
        heartbeat_every=float(os.environ.get("WORKER_HEARTBEAT_SECONDS", 15)),
    )


def run_worker_loop() -> None:
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("qiskit", "stevedore", "qiskit_ibm_runtime"):  # per-pass transpiler logs
        logging.getLogger(noisy).setLevel(logging.WARNING)
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())  # finish the current job, then exit
    build_worker().run_forever(stop)


if __name__ == "__main__":
    run_worker_loop()
