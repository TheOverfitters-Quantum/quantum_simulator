"""SS-02 API & session management — entry point.

This module hosts the synchronous fast path of the HLD 3.3 (SS-02) contract:
circuit validation, feature extraction and prediction with the published model.
Long work (simulation, training, large reports) is handed to the job queue and
runs in services/worker.

The schema is set up with ``alembic upgrade head`` before the app starts (HLD 3.8.1).
"""
from fastapi import Depends, FastAPI
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app import auth
from app.db import get_db
from app.jobs import get_queue, get_store
from app.routers import auth as auth_router, calibration, circuits, comparisons, models, simulations, users

auth.check_settings()  # refuse to start with a weak API_SECRET_KEY outside development

app = FastAPI(
    title="Kuantum Simülatör Platformu API",
    version="0.2.0",
    description="Devre girişi, doğrulama, kalibrasyon bağlamı ve tahmin orkestrasyonu.",
)


@app.get("/health", tags=["ops"])
def health() -> dict:
    """Is the process up — a quick answer without checking dependencies (HLD 3.7.5)."""
    return {"status": "ok"}


@app.get("/readiness", tags=["ops"])
def readiness(db=Depends(get_db), queue=Depends(get_queue), store=Depends(get_store)):
    """Are the database, the job queue and the object store usable (HLD 3.7.5)? 503 if not.

    ``prediction_model`` names the published model, or is null (then only prediction
    jobs are refused); it does not make the service unready.
    """
    checks = {}
    try:
        db.execute(text("SELECT 1"))
        checks["database"] = "ok"
    except Exception:  # noqa: BLE001
        checks["database"] = "unavailable"
    checks["queue"] = "ok" if queue.ping() else "unavailable"
    try:
        store.exists("readiness-probe")
        checks["object_store"] = "ok"
    except Exception:  # noqa: BLE001
        checks["object_store"] = "unavailable"
    ready = all(v == "ok" for v in checks.values())
    # Informational: without a published model only prediction jobs are refused (409).
    model = None
    if checks["database"] == "ok":
        mv = simulations.published_model(db)
        model = {"id": mv.id, "name": mv.name, "version": mv.version} if mv else None
    return JSONResponse({"status": "ready" if ready else "not_ready", "checks": checks,
                         "prediction_model": model},
                        status_code=200 if ready else 503)


app.include_router(auth_router.router)  # SS-03 — login, password change
app.include_router(users.router)  # SS-03 — user management (admin)
app.include_router(circuits.router)  # SS-04 — circuit input & validation (FR-01..FR-05)
app.include_router(calibration.router)  # SS-05 — kalibrasyon (fake backend, KD-02)
app.include_router(models.router)  # SS-11 — model registry and publishing (FR-15)
app.include_router(simulations.router)  # SS-06/07/09/10 — queued jobs, reports and export
app.include_router(comparisons.router)  # KD-13 — device comparison
