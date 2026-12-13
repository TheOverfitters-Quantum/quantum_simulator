"""SS-11 Model registry and publishing flow (FR-15).

* ``POST /models`` registers a trained bundle as a **draft** (version = last + 1).
* ``POST /models/{id}/publish`` makes it the **published** version of its name; the
  previously published one is **archived**. Publishing an archived version again is a
  rollback.
* Quality gate (refuses with 409 unless ``force``):
  - the version must carry cross-validation results (``metrics.cv_tvd``);
  - if the current published version was evaluated on the same dataset, the new one
    must not be worse on it.
* ``GET /models/published/{name}`` is what prediction uses.
* ``POST /models/{id}/adaptations`` records a few-shot device adaptation (KD-17)
  fitted offline; an accepted one becomes the device's active adaptation for that
  version (the previous one is deactivated) and the worker applies it.

There is no authentication yet (Faz 4, SS-03); until then these endpoints must not be
exposed outside the internal network.
"""
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app import models
from app.auth import current_user, require_role
from app.db import get_db
from app.schemas.models import (
    AdaptationOut,
    AdaptationRegistration,
    ModelRegistration,
    ModelVersionOut,
    PublishRequest,
    PublishResult,
)

router = APIRouter(prefix="/models", tags=["models"], dependencies=[Depends(current_user)])
# Reading the registry needs a signed-in user; changing it needs model_manager (SS-03).
_manager = [Depends(require_role("model_manager"))]

GATE_METRIC = "cv_tvd"  # lower is better (mean TVD to reference, leave-device-out)


def _error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "message": message})


def _get(db: Session, model_id: str) -> models.ModelVersion:
    row = db.get(models.ModelVersion, model_id)
    if row is None:
        raise _error(404, "MODEL_NOT_FOUND", f"Model version not found: {model_id}")
    return row


def _published(db: Session, name: str):
    return (
        db.query(models.ModelVersion)
        .filter(models.ModelVersion.name == name, models.ModelVersion.status == "published")
        .one_or_none()
    )


@router.post("", status_code=201, response_model=ModelVersionOut, dependencies=_manager)
def register_model(body: ModelRegistration, db: Session = Depends(get_db)):
    if db.query(models.ModelVersion).filter_by(bundle_id=body.bundle_id).first() is not None:
        raise _error(409, "BUNDLE_ALREADY_REGISTERED", f"Bundle already registered: {body.bundle_id}")
    last = db.query(func.max(models.ModelVersion.version)).filter_by(name=body.name).scalar() or 0
    row = models.ModelVersion(**body.model_dump(), version=last + 1, status="draft")
    db.add(row)
    try:
        db.commit()
    except IntegrityError:  # concurrent registration took the same version number
        db.rollback()
        raise _error(409, "CONFLICT", "Concurrent registration, retry.")
    db.refresh(row)
    return row


@router.get("", response_model=list[ModelVersionOut])
def list_models(name: str | None = None, status: str | None = None, bundle_id: str | None = None,
                db: Session = Depends(get_db)):
    if status is not None and status not in models.MODEL_STATUSES:
        raise _error(422, "BAD_STATUS", f"status must be one of {models.MODEL_STATUSES}")
    q = db.query(models.ModelVersion)
    if name is not None:
        q = q.filter_by(name=name)
    if status is not None:
        q = q.filter_by(status=status)
    if bundle_id is not None:
        q = q.filter_by(bundle_id=bundle_id)
    return q.order_by(models.ModelVersion.name, models.ModelVersion.version.desc()).all()


@router.get("/published/{name}", response_model=ModelVersionOut)
def get_published(name: str, db: Session = Depends(get_db)):
    row = _published(db, name)
    if row is None:
        raise _error(404, "NO_PUBLISHED_MODEL", f"No published version of {name}")
    return row


@router.get("/{model_id}", response_model=ModelVersionOut)
def get_model(model_id: str, db: Session = Depends(get_db)):
    return _get(db, model_id)


def quality_gate(candidate: models.ModelVersion, current) -> dict:
    """Why the candidate may (not) be published; ``ok`` is the verdict."""
    score = (candidate.metrics or {}).get(GATE_METRIC)
    if score is None:
        return {"ok": False, "code": "NOT_EVALUATED",
                "message": f"No {GATE_METRIC} in metrics: train with cross-validation (--cv-folds)."}
    if current is None:
        return {"ok": True, "code": "FIRST_PUBLISHED", GATE_METRIC: score}
    current_score = (current.metrics or {}).get(GATE_METRIC)
    same_data = (candidate.training or {}).get("dataset_files") == (current.training or {}).get("dataset_files")
    if current_score is None or not same_data:
        return {"ok": True, "code": "NOT_COMPARABLE", GATE_METRIC: score, "current": current_score,
                "message": "Evaluated on a different dataset than the published version; not compared."}
    if score > current_score:
        return {"ok": False, "code": "WORSE_THAN_PUBLISHED", GATE_METRIC: score, "current": current_score,
                "message": f"{GATE_METRIC} {score:.4f} is worse than the published {current_score:.4f}."}
    return {"ok": True, "code": "NOT_WORSE", GATE_METRIC: score, "current": current_score}


@router.post("/{model_id}/publish", response_model=PublishResult, dependencies=_manager)
def publish_model(model_id: str, body: PublishRequest | None = None, db: Session = Depends(get_db)):
    body = body or PublishRequest()
    row = _get(db, model_id)
    if row.status == "published":
        raise _error(409, "ALREADY_PUBLISHED", f"{row.name} v{row.version} is already published")
    current = _published(db, row.name)
    gate = quality_gate(row, current)
    if not gate["ok"] and not body.force:
        raise _error(409, gate["code"], gate["message"])
    gate["forced"] = not gate["ok"]
    now = datetime.now(timezone.utc)
    if current is not None:
        current.status, current.archived_at = "archived", now
        db.flush()  # free the "one published per name" slot first
    row.status, row.published_at, row.archived_at = "published", now, None
    if body.notes:
        row.notes = body.notes
    try:
        db.commit()
    except IntegrityError:  # another publish of the same name won the race
        db.rollback()
        raise _error(409, "CONFLICT", "Concurrent publish, retry.")
    db.refresh(row)
    if current is not None:
        db.refresh(current)
    return PublishResult(published=row, archived=current, gate=gate)


@router.post("/{model_id}/archive", response_model=ModelVersionOut, dependencies=_manager)
def archive_model(model_id: str, db: Session = Depends(get_db)):
    row = _get(db, model_id)
    if row.status == "archived":
        raise _error(409, "ALREADY_ARCHIVED", f"{row.name} v{row.version} is already archived")
    row.status, row.archived_at = "archived", datetime.now(timezone.utc)
    db.commit()
    db.refresh(row)
    return row


# --- device adaptations (KD-17) ------------------------------------------------


def _adaptations(db: Session, model_id: str):
    return db.query(models.DeviceAdaptation).filter_by(model_version_id=model_id)


@router.post("/{model_id}/adaptations", status_code=201, response_model=AdaptationOut)
def register_adaptation(model_id: str, body: AdaptationRegistration, db: Session = Depends(get_db),
                        user: models.User = Depends(require_role("model_manager"))):
    from quant_core.calibration import UnknownDeviceError, get_backend

    row = _get(db, model_id)
    if body.bundle_id != row.bundle_id:
        raise _error(409, "BUNDLE_MISMATCH",
                     f"The adaptation was fitted on {body.bundle_id}, not on {row.bundle_id}.")
    try:
        get_backend(body.device_id)
    except UnknownDeviceError:
        raise _error(422, "UNKNOWN_DEVICE", f"Unknown device: {body.device_id}")
    now = datetime.now(timezone.utc)
    if body.accepted:
        for old in _adaptations(db, model_id).filter_by(device_id=body.device_id, active=True):
            old.active, old.deactivated_at = False, now
        db.flush()  # free the "one active per device" slot first
    adaptation = models.DeviceAdaptation(
        model_version_id=model_id, device_id=body.device_id, shift_theta=body.shift[0], shift_phi=body.shift[1],
        accepted=body.accepted, active=body.accepted, evidence=body.evidence,
        measurements_sha256=body.measurements_sha256, owner_id=user.id,
    )
    db.add(adaptation)
    try:
        db.commit()
    except IntegrityError:  # another registration for the same device won the race
        db.rollback()
        raise _error(409, "CONFLICT", "Concurrent adaptation, retry.")
    db.refresh(adaptation)
    return adaptation


@router.get("/{model_id}/adaptations", response_model=list[AdaptationOut])
def list_adaptations(model_id: str, device_id: str | None = None, active: bool | None = None,
                     db: Session = Depends(get_db)):
    _get(db, model_id)
    q = _adaptations(db, model_id)
    if device_id is not None:
        q = q.filter_by(device_id=device_id)
    if active is not None:
        q = q.filter_by(active=active)
    return q.order_by(models.DeviceAdaptation.created_at.desc()).all()


@router.post("/{model_id}/adaptations/{adaptation_id}/deactivate", response_model=AdaptationOut,
             dependencies=_manager)
def deactivate_adaptation(model_id: str, adaptation_id: str, db: Session = Depends(get_db)):
    row = _adaptations(db, model_id).filter_by(id=adaptation_id).one_or_none()
    if row is None:
        raise _error(404, "ADAPTATION_NOT_FOUND", f"Adaptation not found: {adaptation_id}")
    if not row.active:
        raise _error(409, "NOT_ACTIVE", "The adaptation is not active.")
    row.active, row.deactivated_at = False, datetime.now(timezone.utc)
    db.commit()
    db.refresh(row)
    return row
