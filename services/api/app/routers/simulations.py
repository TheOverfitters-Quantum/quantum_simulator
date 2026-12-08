"""SS-06 simulation jobs over the queue (SS-10): ideal and baseline (FR-07, FR-08).

POST starts a job and answers 202 at once; the worker runs it. GET polls the status;
``/result`` returns the distributions from the object store (hash-checked) and the
metrics (FR-11) once the job has succeeded.
"""
import hashlib
from typing import Optional

from fastapi import APIRouter, Depends, Query
from fastapi import HTTPException
from sqlalchemy.orm import Session

from app import models
from app.db import get_db
from app.jobs import JobQueue, get_queue, get_store, now
from app.schemas.simulations import SimulationJobOut, SimulationRequest, SimulationResult
from quant_core import storage

router = APIRouter(prefix="/simulations", tags=["simulations"])


def _error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "message": message})


def default_seed(session_id: str) -> int:
    return int(hashlib.sha256(f"simulation:{session_id}".encode()).hexdigest()[:8], 16) & 0x7FFFFFFF


def _get(db: Session, job_id: str) -> models.SimulationJob:
    job = db.get(models.SimulationJob, job_id)
    if job is None:
        raise _error(404, "JOB_NOT_FOUND", f"No simulation job {job_id}")
    return job


@router.post("", response_model=SimulationJobOut, status_code=202)
def start_simulation(
    payload: SimulationRequest, db: Session = Depends(get_db), queue: JobQueue = Depends(get_queue)
):
    if db.get(models.AnalysisSession, payload.analysis_session_id) is None:
        raise _error(404, "SESSION_NOT_FOUND", f"No analysis session {payload.analysis_session_id}")
    job = models.SimulationJob(
        analysis_session_id=payload.analysis_session_id,
        kinds=sorted(set(payload.kinds)),
        shots=payload.shots,
        seed=payload.seed if payload.seed is not None else default_seed(payload.analysis_session_id),
        status="queued", attempts=0, max_attempts=3,
    )
    db.add(job)
    db.commit()  # the row exists before any worker can see the id
    if queue.push(job.id):
        job.enqueued_at = now()
        db.commit()
    db.refresh(job)
    return job


@router.get("", response_model=list[SimulationJobOut])
def list_simulations(
    analysis_session_id: Optional[str] = None,
    status: Optional[str] = Query(default=None, pattern="^(queued|running|succeeded|failed)$"),
    limit: int = Query(default=50, ge=1, le=500),
    db: Session = Depends(get_db),
):
    q = db.query(models.SimulationJob)
    if analysis_session_id:
        q = q.filter(models.SimulationJob.analysis_session_id == analysis_session_id)
    if status:
        q = q.filter(models.SimulationJob.status == status)
    return q.order_by(models.SimulationJob.created_at.desc()).limit(limit).all()


@router.get("/{job_id}", response_model=SimulationJobOut)
def get_simulation(job_id: str, db: Session = Depends(get_db)):
    return _get(db, job_id)


@router.get("/{job_id}/result", response_model=SimulationResult)
def get_simulation_result(
    job_id: str, db: Session = Depends(get_db), store: storage.ObjectStore = Depends(get_store)
):
    job = _get(db, job_id)
    if job.status != "succeeded":
        raise _error(409, "JOB_NOT_FINISHED", f"Job is {job.status}")
    distributions = {}
    for kind, ref in (job.results or {}).items():
        try:
            distributions[kind] = storage.get_json(store, ref["key"], expected_sha256=ref["sha256"])
        except storage.ObjectNotFound:
            raise _error(410, "RESULT_MISSING", f"Stored {kind} distribution is gone")
        except storage.IntegrityError:
            raise _error(500, "RESULT_CORRUPTED", f"Stored {kind} distribution failed its hash check")
    return SimulationResult(
        job_id=job.id, analysis_session_id=job.analysis_session_id,
        device_id=job.analysis_session.device_id, distributions=distributions, metrics=job.metrics or {},
    )
