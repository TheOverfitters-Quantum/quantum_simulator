"""SS-06/SS-07 jobs over the queue (SS-10): ideal, baseline and ML prediction (FR-07..FR-10).

Every job belongs to the user who started it (SS-03): others get 404, as if it did
not exist; administrators see all jobs. POST starts a job and answers 202 at once; the worker runs it. GET polls the status;
``/result`` returns the distributions from the object store (hash-checked) and the
metrics (FR-11) once the job has succeeded.
"""
import hashlib
import os
from typing import Optional

from fastapi import APIRouter, Depends, Query
from fastapi import HTTPException
from fastapi.responses import JSONResponse, Response
from sqlalchemy.orm import Session

from app import models
from app.auth import can_see, current_user, has_role
from app.db import get_db
from app.jobs import JobQueue, get_queue, get_store, now
from app.limits import check_job_quota, limit_work
from app.reports import ReportError, build_report
from app.schemas.simulations import SimulationJobOut, SimulationRequest, SimulationResult
from quant_core import storage

router = APIRouter(prefix="/simulations", tags=["simulations"])

# The model that answers prediction jobs unless the request pins a version (KD-08).
PREDICTION_MODEL_NAME = os.environ.get("PREDICTION_MODEL_NAME", "twin_gbm")


def _error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "message": message})


def default_seed(session_id: str) -> int:
    return int(hashlib.sha256(f"simulation:{session_id}".encode()).hexdigest()[:8], 16) & 0x7FFFFFFF


def published_model(db: Session, name: str = PREDICTION_MODEL_NAME) -> Optional[models.ModelVersion]:
    return (db.query(models.ModelVersion)
            .filter(models.ModelVersion.name == name, models.ModelVersion.status == "published").first())


def _pin_model(db: Session, payload: SimulationRequest) -> Optional[str]:
    if "prediction" not in payload.kinds:
        if payload.model_version_id:
            raise _error(422, "MODEL_WITHOUT_PREDICTION", "model_version_id needs the 'prediction' kind")
        return None
    return pin_model(db, payload.model_version_id)


def pin_model(db: Session, model_version_id: Optional[str]) -> str:
    """The model version a prediction job will use: the one asked for (not a draft), or
    the version published now."""
    if model_version_id:
        mv = db.get(models.ModelVersion, model_version_id)
        if mv is None:
            raise _error(404, "MODEL_NOT_FOUND", f"No model version {model_version_id}")
        if mv.status == "draft":
            raise _error(409, "MODEL_IS_DRAFT", "Draft versions have not passed the quality gate; publish first")
        return mv.id
    mv = published_model(db)
    if mv is None:
        raise _error(409, "NO_PUBLISHED_MODEL", f"No published version of {PREDICTION_MODEL_NAME!r}")
    return mv.id


def _get(db: Session, job_id: str, user: models.User) -> models.SimulationJob:
    job = db.get(models.SimulationJob, job_id)
    if job is None or not can_see(user, job.owner_id):
        raise _error(404, "JOB_NOT_FOUND", f"No simulation job {job_id}")
    return job


@router.post("", response_model=SimulationJobOut, status_code=202)
def start_simulation(
    payload: SimulationRequest, db: Session = Depends(get_db), queue: JobQueue = Depends(get_queue),
    user: models.User = Depends(limit_work()),
):
    session = db.get(models.AnalysisSession, payload.analysis_session_id)
    if session is None or not can_see(user, session.owner_id):
        raise _error(404, "SESSION_NOT_FOUND", f"No analysis session {payload.analysis_session_id}")
    check_job_quota(db, user, 1)
    model_version_id = _pin_model(db, payload)
    job = models.SimulationJob(
        analysis_session_id=payload.analysis_session_id,
        kinds=sorted(set(payload.kinds)),
        model_version_id=model_version_id,
        shots=payload.shots,
        seed=payload.seed if payload.seed is not None else default_seed(payload.analysis_session_id),
        status="queued", attempts=0, max_attempts=3, owner_id=user.id,
    )
    enqueue(db, queue, [job])
    db.refresh(job)
    return job


def enqueue(db: Session, queue: JobQueue, jobs: list[models.SimulationJob]) -> None:
    """Write the rows first, then push their ids: a worker never sees an id without a
    row. A failed push leaves ``enqueued_at`` empty and the reaper re-queues the job."""
    db.add_all(jobs)
    db.commit()
    pushed = [job for job in jobs if queue.push(job.id)]
    if pushed:
        for job in pushed:
            job.enqueued_at = now()
        db.commit()


@router.get("", response_model=list[SimulationJobOut])
def list_simulations(
    analysis_session_id: Optional[str] = None,
    status: Optional[str] = Query(default=None, pattern="^(queued|running|succeeded|failed)$"),
    limit: int = Query(default=50, ge=1, le=500),
    db: Session = Depends(get_db),
    user: models.User = Depends(current_user),
):
    """Your jobs, newest first (administrators: everyone's)."""
    q = db.query(models.SimulationJob)
    if not has_role(user, "admin"):
        q = q.filter(models.SimulationJob.owner_id == user.id)
    if analysis_session_id:
        q = q.filter(models.SimulationJob.analysis_session_id == analysis_session_id)
    if status:
        q = q.filter(models.SimulationJob.status == status)
    return q.order_by(models.SimulationJob.created_at.desc()).limit(limit).all()


@router.get("/{job_id}", response_model=SimulationJobOut)
def get_simulation(job_id: str, db: Session = Depends(get_db), user: models.User = Depends(current_user)):
    return _get(db, job_id, user)


@router.get("/{job_id}/result", response_model=SimulationResult)
def get_simulation_result(
    job_id: str, db: Session = Depends(get_db), store: storage.ObjectStore = Depends(get_store),
    user: models.User = Depends(current_user),
):
    job = _get(db, job_id, user)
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
        device_id=job.analysis_session.device_id, model_version_id=job.model_version_id,
        distributions=distributions, metrics=job.metrics or {},
    )


# --- reports (FR-12) and export (FR-17) ------------------------------------------


def _report(db: Session, store: storage.ObjectStore, job_id: str, user: models.User) -> dict:
    _get(db, job_id, user)  # 404 unless the caller may see the job
    try:
        return build_report(db, store, job_id)
    except ReportError as exc:
        raise _error(exc.status, exc.code, exc.message)


@router.get("/{job_id}/report", summary="Analysis report (JSON)")
def get_report(
    job_id: str,
    download: bool = Query(default=False, description="Dosya olarak indir (Content-Disposition)."),
    db: Session = Depends(get_db),
    store: storage.ObjectStore = Depends(get_store),
    user: models.User = Depends(current_user),
):
    """Everything about a finished job in one document: circuit, device calibration of the
    qubits used, transpilation, distributions, metrics, prediction and uncertainty, and
    what is needed to reproduce it. The same job always gives the same report."""
    report = _report(db, store, job_id, user)
    headers = {"Content-Disposition": f'attachment; filename="report-{job_id}.json"'} if download else None
    return JSONResponse(report, headers=headers)


@router.get(
    "/{job_id}/report.pdf",
    summary="Analysis report (PDF)",
    response_class=Response,
    responses={200: {"content": {"application/pdf": {}}}},
)
def get_report_pdf(job_id: str, db: Session = Depends(get_db), store: storage.ObjectStore = Depends(get_store),
                   user: models.User = Depends(current_user)):
    from app.report_pdf import render_pdf

    pdf = render_pdf(_report(db, store, job_id, user))
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="report-{job_id}.pdf"'})
