"""SS-05 Calibration — fake backend source (KD-02).

The data are real calibration records of retired IBM devices. The ``source`` field is
always "open-source-fake-backend"; it is never shown as if it were live device data
(HLD 3.8.4 graceful degradation).

Snapshots are append-only: the same calibration of the same device is written once.
"""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.auth import current_user
from app.calibration_store import get_or_create_snapshot
from app.db import get_db
from quant_core.calibration import SOURCE_FAKE_BACKEND, UnknownDeviceError, list_devices

router = APIRouter(prefix="/calibration", tags=["calibration"], dependencies=[Depends(current_user)])


@router.get("/backends")
def get_backends() -> dict:
    """Available devices and their qubit counts."""
    return {"source": SOURCE_FAKE_BACKEND, "backends": list_devices()}


@router.get("/snapshot/{device_id}")
def get_backend_snapshot(
    device_id: str, include_details: bool = False, db: Session = Depends(get_db)
) -> dict:
    """The device's calibration snapshot: a summary and, on request, per-qubit/per-gate detail."""
    try:
        row, snap, created = get_or_create_snapshot(db, device_id)
    except UnknownDeviceError:
        raise HTTPException(
            status_code=404,
            detail={"code": "UNKNOWN_DEVICE", "message": f"Bilinmeyen cihaz: {device_id}"},
        )

    body = {
        "id": row.id,
        "device_id": row.device_id,
        "source": row.source,
        "num_qubits": row.num_qubits,
        "calibrated_at": row.calibrated_at.isoformat() if row.calibrated_at else None,
        "fetched_at": row.fetched_at.isoformat() if row.fetched_at else None,
        "checksum": row.checksum,
        "created": created,
        "summary": snap.summary(),
        "coupling_map_edges": len(row.coupling_map),
        "basis_gates": row.basis_gates,
    }
    if include_details:
        body["coupling_map"] = row.coupling_map
        body["qubits"] = [
            {
                "qubit": q.qubit,
                "t1_us": q.t1_us,
                "t2_us": q.t2_us,
                "frequency_ghz": q.frequency_ghz,
                "readout_error": q.readout_error,
                "prob_meas0_prep1": q.prob_meas0_prep1,
                "prob_meas1_prep0": q.prob_meas1_prep0,
                "readout_length_ns": q.readout_length_ns,
            }
            for q in row.qubits
        ]
        body["gates"] = [
            {"gate": g.gate, "qubits": g.qubits, "error": g.error, "duration_ns": g.duration_ns}
            for g in row.gates
        ]
    return body
