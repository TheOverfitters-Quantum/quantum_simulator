"""Kalibrasyon snapshot'larının kalıcılaştırılması (HLD 3.5.4: append-only).

quant_core snapshot'ı üretir; bu modül onu veritabanına bir kez yazar ve aynı
kalibrasyon için aynı satırı döndürür.
"""
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app import models
from quant_core.calibration import CalibrationSnapshot, get_snapshot


def get_or_create_snapshot(
    db: Session, device_id: str
) -> tuple[models.CalibrationSnapshot, CalibrationSnapshot, bool]:
    """(satır, quant_core snapshot'ı, yeni mi) döndürür.

    Bilinmeyen cihazda quant_core.calibration.UnknownDeviceError yükselir.
    """
    snap = get_snapshot(device_id)
    checksum = snap.checksum
    row = _find(db, device_id, checksum)
    if row is not None:
        return row, snap, False

    row = models.CalibrationSnapshot(
        device_id=snap.device_id,
        source=snap.source,
        num_qubits=snap.num_qubits,
        calibrated_at=snap.calibrated_at,
        checksum=checksum,
        basis_gates=list(snap.basis_gates),
        coupling_map=[list(edge) for edge in snap.coupling_map],
        qubits=[
            models.QubitCalibration(
                qubit=q.qubit,
                t1_us=q.t1_us,
                t2_us=q.t2_us,
                frequency_ghz=q.frequency_ghz,
                readout_error=q.readout_error,
                prob_meas0_prep1=q.prob_meas0_prep1,
                prob_meas1_prep0=q.prob_meas1_prep0,
                readout_length_ns=q.readout_length_ns,
            )
            for q in snap.qubits
        ],
        gates=[
            models.GateCalibration(
                gate=g.gate, qubits=list(g.qubits), error=g.error, duration_ns=g.duration_ns
            )
            for g in snap.gates
        ],
    )
    db.add(row)
    try:
        db.commit()
    except IntegrityError:
        # Eşzamanlı başka bir istek aynı snapshot'ı yazdı; onunkini kullan.
        db.rollback()
        return _find(db, device_id, checksum), snap, False
    db.refresh(row)
    return row, snap, True


def _find(db: Session, device_id: str, checksum: str):
    return (
        db.query(models.CalibrationSnapshot)
        .filter_by(device_id=device_id, checksum=checksum)
        .one_or_none()
    )
