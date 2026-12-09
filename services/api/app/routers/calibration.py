"""SS-05 Kalibrasyon — fake backend kaynağı (KD-02).

Veri, emekli IBM cihazlarının gerçek kalibrasyon kayıtlarıdır. ``source`` alanı her
zaman "open-source-fake-backend" olarak döner; canlı cihaz verisiymiş gibi
gösterilmez (HLD 3.8.4 güvenli bozunma).

Snapshot'lar append-only'dir: aynı cihazın aynı kalibrasyonu bir kez yazılır.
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
    """Kullanılabilir cihazlar ve qubit sayıları."""
    return {"source": SOURCE_FAKE_BACKEND, "backends": list_devices()}


@router.get("/snapshot/{device_id}")
def get_backend_snapshot(
    device_id: str, include_details: bool = False, db: Session = Depends(get_db)
) -> dict:
    """Cihazın kalibrasyon snapshot'ı: özet, ve istenirse qubit/kapı bazlı ayrıntı."""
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
