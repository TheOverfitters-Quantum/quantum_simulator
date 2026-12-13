"""The worker's view of the job table (owned by the API: services/api/app/models.py).

Tables are reflected from the database, so the schema is defined once, in the API's
migrations. Every state change is a conditional UPDATE, which is what makes claiming,
heartbeats and reaping safe with several workers and duplicate deliveries.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import Column, MetaData, Table, Uuid, and_, or_, select, update
from sqlalchemy.engine import Engine


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class JobContext:
    id: str
    attempts: int
    max_attempts: int
    kinds: list[str]
    shots: int
    seed: int
    device_id: str
    qasm: str
    optimization_level: int
    seed_transpiler: int
    initial_layout: list[int]
    model_version_id: Optional[str] = None


class JobStore:
    def __init__(self, engine: Engine):
        self.engine = engine
        md = MetaData()

        def reflect(name: str, *uuid_columns: str) -> Table:
            # UUIDs are explicit so that SQLite (CHAR(32)) and PostgreSQL (uuid) both
            # take and return the canonical string form.
            cols = [Column(c, Uuid(as_uuid=False), primary_key=(c == "id")) for c in uuid_columns]
            return Table(name, md, *cols, autoload_with=engine, extend_existing=True)

        self.jobs = reflect("simulation_jobs", "id", "analysis_session_id", "model_version_id")
        self.model_versions = reflect("model_versions", "id")
        self.sessions = reflect("analysis_sessions", "id", "circuit_id", "calibration_snapshot_id", "transpilation_id")
        self.circuits = reflect("circuits", "id")
        self.transpilations = reflect("circuit_transpilations", "id", "circuit_id", "calibration_snapshot_id")
        self.adaptations = reflect("device_adaptations", "id", "model_version_id", "owner_id")

    # --- claiming and leases ----------------------------------------------

    def claim(self, job_id: str, worker_id: str, lease: timedelta) -> bool:
        now = utcnow()
        with self.engine.begin() as conn:
            res = conn.execute(
                update(self.jobs)
                .where(self.jobs.c.id == job_id, self.jobs.c.status == "queued")
                .values(status="running", worker_id=worker_id, lease_expires_at=now + lease,
                        attempts=self.jobs.c.attempts + 1, started_at=now)
            )
        return res.rowcount == 1

    def _mine(self, job_id: str, worker_id: str):
        return and_(self.jobs.c.id == job_id, self.jobs.c.worker_id == worker_id, self.jobs.c.status == "running")

    def heartbeat(self, job_id: str, worker_id: str, lease: timedelta) -> bool:
        """Extend the lease; False means the lease was lost (the job was reaped)."""
        with self.engine.begin() as conn:
            res = conn.execute(update(self.jobs).where(self._mine(job_id, worker_id))
                               .values(lease_expires_at=utcnow() + lease))
        return res.rowcount == 1

    def context(self, job_id: str) -> JobContext:
        j, s, c, t = self.jobs, self.sessions, self.circuits, self.transpilations
        q = (
            select(j.c.id, j.c.attempts, j.c.max_attempts, j.c.kinds, j.c.shots, j.c.seed, s.c.device_id,
                   c.c.qasm_text, t.c.optimization_level, t.c.seed_transpiler, t.c.initial_layout,
                   j.c.model_version_id)
            .select_from(j.join(s, j.c.analysis_session_id == s.c.id)
                         .join(c, s.c.circuit_id == c.c.id)
                         .join(t, s.c.transpilation_id == t.c.id))
            .where(j.c.id == job_id)
        )
        with self.engine.connect() as conn:
            r = conn.execute(q).one()
        return JobContext(str(r.id), r.attempts, r.max_attempts, list(r.kinds), r.shots, r.seed, r.device_id,
                          r.qasm_text, r.optimization_level, r.seed_transpiler, list(r.initial_layout),
                          str(r.model_version_id) if r.model_version_id else None)

    # --- endings ------------------------------------------------------------

    def succeed(self, job_id: str, worker_id: str, results: dict, metrics: dict, info: dict) -> bool:
        with self.engine.begin() as conn:
            res = conn.execute(
                update(self.jobs).where(self._mine(job_id, worker_id))
                .values(status="succeeded", results=results, metrics=metrics, info=info,
                        finished_at=utcnow(), lease_expires_at=None, error_code=None, error_message=None)
            )
        return res.rowcount == 1

    def fail(self, job_id: str, worker_id: str, code: str, message: str) -> bool:
        with self.engine.begin() as conn:
            res = conn.execute(
                update(self.jobs).where(self._mine(job_id, worker_id))
                .values(status="failed", error_code=code, error_message=message[:2000],
                        finished_at=utcnow(), lease_expires_at=None)
            )
        return res.rowcount == 1

    def requeue(self, job_id: str, worker_id: str, code: str, message: str) -> bool:
        """Give the job back after a transient error; the caller pushes the id again."""
        with self.engine.begin() as conn:
            res = conn.execute(
                update(self.jobs).where(self._mine(job_id, worker_id))
                .values(status="queued", worker_id=None, lease_expires_at=None, enqueued_at=utcnow(),
                        error_code=code, error_message=message[:2000])
            )
        return res.rowcount == 1

    # --- reaper -------------------------------------------------------------

    def reap(self, requeue_after: timedelta) -> tuple[list[str], list[str]]:
        """Recover jobs nobody is working on.

        * running with an expired lease (worker died): back to the queue, or failed
          with ``LEASE_EXPIRED`` once ``max_attempts`` is used up;
        * queued but never pushed, or pushed long ago (Redis lost it): push again.

        Returns (ids to push, ids failed).
        """
        now = utcnow()
        j = self.jobs
        push, failed = [], []
        with self.engine.begin() as conn:
            expired = conn.execute(select(j.c.id, j.c.attempts, j.c.max_attempts)
                                   .where(j.c.status == "running", j.c.lease_expires_at < now)).all()
            for r in expired:
                cond = and_(j.c.id == r.id, j.c.status == "running", j.c.lease_expires_at < now)
                if r.attempts < r.max_attempts:
                    res = conn.execute(update(j).where(cond).values(
                        status="queued", worker_id=None, lease_expires_at=None, enqueued_at=now,
                        error_code="LEASE_EXPIRED", error_message="Worker stopped renewing its lease; retried."))
                    if res.rowcount:
                        push.append(str(r.id))
                else:
                    res = conn.execute(update(j).where(cond).values(
                        status="failed", lease_expires_at=None, finished_at=now, error_code="LEASE_EXPIRED",
                        error_message=f"Worker stopped renewing its lease on attempt {r.attempts} of {r.max_attempts}."))
                    if res.rowcount:
                        failed.append(str(r.id))
            stale = and_(j.c.status == "queued",
                         or_(j.c.enqueued_at.is_(None), j.c.enqueued_at < now - requeue_after))
            for (job_id,) in conn.execute(select(j.c.id).where(stale)).all():
                res = conn.execute(update(j).where(and_(j.c.id == job_id, stale)).values(enqueued_at=now))
                if res.rowcount:
                    push.append(str(job_id))
        return push, failed

    def active_adaptation(self, model_version_id: str, device_id: str) -> Optional[dict]:
        """The device's active few-shot adaptation for this model version (KD-17), if any."""
        a = self.adaptations
        with self.engine.connect() as conn:
            r = conn.execute(select(a.c.id, a.c.shift_theta, a.c.shift_phi).where(
                a.c.model_version_id == model_version_id, a.c.device_id == device_id, a.c.active.is_(True),
            )).mappings().first()
        return dict(r) if r else None

    def status(self, job_id: str) -> Optional[dict]:
        with self.engine.connect() as conn:
            r = conn.execute(select(self.jobs).where(self.jobs.c.id == job_id)).mappings().first()
        return dict(r) if r else None
