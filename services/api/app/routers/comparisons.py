"""Device comparison (KD-13): one circuit, several devices, ranked by the model.

POST validates the circuit once, prepares an analysis session per device (devices the
circuit does not fit are reported, not fatal) and queues one ideal + baseline +
prediction job per device with the same shots, seed and model version. GET returns the
status, the ranking and a Turkish summary; ``/report.pdf`` the same as a PDF.
"""
import hashlib
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from sqlalchemy.orm import Session

from app import models
from app.auth import can_see, current_user, has_role
from app.comparisons import build_view, render_pdf
from app.db import get_db
from app.jobs import JobQueue, get_queue
from app.limits import check_job_quota, limit_work
from app.routers.circuits import CircuitRejected, parse_circuit, prepare_session
from app.routers.simulations import enqueue, pin_model
from app.schemas.comparisons import ComparisonListItem, ComparisonRequest
from quant_core.calibration import list_devices

router = APIRouter(prefix="/comparisons", tags=["comparisons"])

KINDS = ["baseline", "ideal", "prediction"]


def _error(status: int, code: str, message: str, **extra) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "message": message, **extra})


def comparison_seed(comparison_id: str) -> int:
    return int(hashlib.sha256(f"comparison:{comparison_id}".encode()).hexdigest()[:8], 16) & 0x7FFFFFFF


def _get(db: Session, comparison_id: str, user: models.User) -> models.Comparison:
    comparison = db.get(models.Comparison, comparison_id)
    if comparison is None or not can_see(user, comparison.owner_id):
        raise _error(404, "COMPARISON_NOT_FOUND", f"No comparison {comparison_id}")
    return comparison


@router.post("", status_code=202)
def start_comparison(payload: ComparisonRequest, db: Session = Depends(get_db),
                     queue: JobQueue = Depends(get_queue), user: models.User = Depends(limit_work())):
    device_ids = list(dict.fromkeys(payload.device_ids))  # drop repeats, keep order
    if len(device_ids) < 2:
        raise _error(422, "TOO_FEW_DEVICES", "Give at least two different devices")
    known = {d["device_id"] for d in list_devices()}
    unknown = [d for d in device_ids if d not in known]
    if unknown:
        raise _error(422, "UNKNOWN_DEVICE", f"Unknown devices: {', '.join(unknown)}. See GET /calibration/backends.",
                     devices=unknown)
    # an upper bound (devices the circuit does not fit get no job): checked before any work
    check_job_quota(db, user, len(device_ids))
    try:
        circuit = parse_circuit(payload.qasm)
    except CircuitRejected as err:
        raise _error(422, err.code, err.message, line=err.line, field=err.field)
    model_version_id = pin_model(db, payload.model_version_id)

    comparison_id = str(uuid.uuid4())
    seed = payload.seed if payload.seed is not None else comparison_seed(comparison_id)
    sessions, excluded = [], {}
    for device_id in device_ids:
        try:
            sessions.append(prepare_session(db, payload.qasm, circuit, device_id, owner_id=user.id))
        except CircuitRejected as err:
            excluded[device_id] = {"code": err.code, "message": err.message}
    if not sessions:
        raise _error(422, "NO_DEVICE_FITS", "The circuit cannot run on any of the devices", excluded=excluded)

    comparison = models.Comparison(
        id=comparison_id, owner_id=user.id, circuit_id=sessions[0].session.circuit_id, device_ids=device_ids,
        excluded=excluded, model_version_id=model_version_id, shots=payload.shots, seed=seed,
    )
    db.add(comparison)
    db.flush()
    enqueue(db, queue, [
        models.SimulationJob(
            analysis_session_id=prepared.session.id, comparison_id=comparison_id, kinds=KINDS,
            model_version_id=model_version_id, shots=payload.shots, seed=seed,
            status="queued", attempts=0, max_attempts=3, owner_id=user.id,
        )
        for prepared in sessions
    ])
    db.refresh(comparison)
    return build_view(db, comparison)


@router.get("", response_model=list[ComparisonListItem])
def list_comparisons(limit: int = Query(default=20, ge=1, le=100), db: Session = Depends(get_db),
                     user: models.User = Depends(current_user)):
    """Your comparisons, newest first (administrators: everyone's)."""
    q = db.query(models.Comparison)
    if not has_role(user, "admin"):
        q = q.filter(models.Comparison.owner_id == user.id)
    items = []
    for c in q.order_by(models.Comparison.created_at.desc()).limit(limit).all():
        view = build_view(db, c)
        items.append(ComparisonListItem(id=c.id, status=view["status"], created_at=c.created_at,
                                        device_ids=c.device_ids, ranking=view["ranking"], progress=view["progress"]))
    return items


@router.get("/{comparison_id}")
def get_comparison(comparison_id: str, db: Session = Depends(get_db), user: models.User = Depends(current_user)):
    """Status, ranking (by predicted TVD to the ideal output) and a Turkish summary."""
    return build_view(db, _get(db, comparison_id, user))


@router.get("/{comparison_id}/report.pdf", response_class=Response,
            responses={200: {"content": {"application/pdf": {}}}})
def get_comparison_pdf(comparison_id: str, db: Session = Depends(get_db),
                       user: models.User = Depends(current_user)):
    view = build_view(db, _get(db, comparison_id, user))
    if view["status"] in ("queued", "running"):
        raise _error(409, "COMPARISON_NOT_FINISHED", f"Comparison is {view['status']}")
    return Response(render_pdf(view), media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="comparison-{comparison_id}.pdf"'})
