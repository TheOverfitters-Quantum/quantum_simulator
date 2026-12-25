"""SS-04 Circuit processing — synchronous fast path (HLD 3.7.1).

Flow (Analysis SC-01, steps 1–4): parse → measurement check → pick device → fit and
mapping check (transpile) → extract features → save. If a step fails, the later ones
do not run and HTTP 422 returns a defined error code (FR-02, NFR-03).

The quantum library is never called directly; all Qiskit work lives in quant_core (KD-03).
"""
import logging
import os
from dataclasses import asdict, dataclass

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from app import models
from app.auth import current_user, has_role
from app.limits import limit_work
from app.calibration_store import get_or_create_snapshot
from app.db import get_db
from app.schemas.circuits import (
    CircuitFeatures,
    CircuitInput,
    CircuitValidationResult,
    TranspilationInfo,
    ValidationError_,
)
from quant_core import circuits as qc_ops
from quant_core.calibration import UnknownDeviceError, get_backend

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/circuits", tags=["circuits"])

DEFAULT_DEVICE_ID = os.environ.get("DEFAULT_DEVICE_ID", "fake_kolkata")


def _rejected(code: str, message: str, line=None, field=None) -> JSONResponse:
    # The raw circuit text is never logged (HLD 3.5.2); only the error code.
    logger.info("circuit rejected: %s", code)
    body = CircuitValidationResult(
        valid=False,
        errors=[ValidationError_(code=code, message=message, line=line, field=field)],
    )
    return JSONResponse(status_code=422, content=body.model_dump())


@router.post(
    "/validate",
    response_model=CircuitValidationResult,
    responses={422: {"model": CircuitValidationResult, "description": "Geçersiz devre"}},
)
def validate_circuit(payload: CircuitInput, db: Session = Depends(get_db),
                     user: models.User = Depends(limit_work())):
    """FR-01..FR-05: validation, capacity/mapping check against the device, feature extraction."""
    device_id = payload.device_id or DEFAULT_DEVICE_ID
    try:
        circuit = parse_circuit(payload.qasm)
        prepared = prepare_session(db, payload.qasm, circuit, device_id, owner_id=user.id)
    except CircuitRejected as err:
        return _rejected(err.code, err.message, line=err.line, field=err.field)
    session = prepared.session
    return CircuitValidationResult(
        valid=True,
        circuit_hash=prepared.circuit_hash,
        device_id=device_id,
        calibration_snapshot_id=session.calibration_snapshot_id,
        features=CircuitFeatures(**asdict(prepared.features)),
        transpilation=_transpilation_info(session.transpilation),
        simulation_risk=qc_ops.simulation_risk(prepared.features.num_qubits),
        analysis_session_id=session.id,
    )


class CircuitRejected(Exception):
    """A circuit or device problem with a defined error code (FR-02)."""

    def __init__(self, code: str, message: str, line=None, field=None):
        super().__init__(message)
        self.code, self.message, self.line, self.field = code, message, line, field


@dataclass
class PreparedSession:
    session: models.AnalysisSession
    circuit_hash: str
    features: qc_ops.LogicalFeatures


def parse_circuit(qasm: str):
    """Parse and require measurements; raises CircuitRejected (field ``qasm``)."""
    try:
        circuit = qc_ops.parse_qasm(qasm)
        qc_ops.require_measurement(circuit)
    except qc_ops.CircuitError as err:
        raise CircuitRejected(err.code, err.message, line=err.line, field="qasm")
    return circuit


def prepare_session(db: Session, qasm: str, circuit, device_id: str, owner_id: str) -> PreparedSession:
    """Device check, transpilation, feature extraction and a new analysis session for an
    already parsed circuit. Also used once per device by comparisons."""
    try:
        backend = get_backend(device_id)
        snapshot_row, _, _ = get_or_create_snapshot(db, device_id)
    except UnknownDeviceError:
        raise CircuitRejected(
            qc_ops.UNKNOWN_DEVICE,
            f"Bilinmeyen cihaz: '{device_id}'. Liste için GET /calibration/backends.",
            field="device_id",
        )
    try:
        transpiled = qc_ops.transpile_for_device(circuit, backend)
    except qc_ops.CircuitError as err:
        raise CircuitRejected(err.code, err.message, field="qasm")
    features = qc_ops.extract_features(circuit)
    circuit_hash = qc_ops.circuit_hash(qasm)
    session = _persist(db, qasm, circuit_hash, features, snapshot_row, transpiled, owner_id=owner_id)
    return PreparedSession(session=session, circuit_hash=circuit_hash, features=features)


def _transpilation_info(row: models.CircuitTranspilation) -> TranspilationInfo:
    return TranspilationInfo(
        optimization_level=row.optimization_level,
        seed_transpiler=row.seed_transpiler,
        depth=row.depth,
        gate_count_total=row.gate_count_total,
        two_qubit_gate_count=row.two_qubit_gate_count,
        initial_layout=row.initial_layout,
        final_layout=row.final_layout,
        active_qubits=row.active_qubits,
    )


def _persist(
    db: Session,
    qasm_text: str,
    circuit_hash: str,
    features: qc_ops.LogicalFeatures,
    snapshot_row: models.CalibrationSnapshot,
    transpiled: qc_ops.TranspileResult,
    owner_id: str,
) -> models.AnalysisSession:
    """Write the Circuit + features + transpile + AnalysisSession in one transaction.

    Resubmitting the same circuit does not create a new Circuit (FR-01); the transpile
    row is also reused for the same circuit + calibration + transpiler settings. Every
    submission is a new analysis session.
    """
    circuit = db.query(models.Circuit).filter_by(circuit_hash=circuit_hash).one_or_none()
    if circuit is None:
        circuit = models.Circuit(
            circuit_hash=circuit_hash,
            qasm_text=qasm_text,
            num_qubits=features.num_qubits,
            num_clbits=features.num_clbits,
        )
        db.add(circuit)
        db.flush()
        db.add(
            models.CircuitFeature(
                circuit_id=circuit.id,
                depth=features.depth,
                gate_count_total=features.gate_count_total,
                single_qubit_gate_count=features.single_qubit_gate_count,
                two_qubit_gate_count=features.two_qubit_gate_count,
                multi_qubit_gate_count=features.multi_qubit_gate_count,
                cx_count=features.cx_count,
                measurement_count=features.measurement_count,
            )
        )

    transpilation = (
        db.query(models.CircuitTranspilation)
        .filter_by(
            circuit_id=circuit.id,
            calibration_snapshot_id=snapshot_row.id,
            optimization_level=transpiled.optimization_level,
            seed_transpiler=transpiled.seed_transpiler,
        )
        .one_or_none()
    )
    if transpilation is None:
        transpilation = models.CircuitTranspilation(
            circuit_id=circuit.id,
            calibration_snapshot_id=snapshot_row.id,
            optimization_level=transpiled.optimization_level,
            seed_transpiler=transpiled.seed_transpiler,
            depth=transpiled.depth,
            gate_count_total=transpiled.gate_count_total,
            two_qubit_gate_count=transpiled.two_qubit_gate_count,
            initial_layout=transpiled.initial_layout,
            final_layout=transpiled.final_layout,
            active_qubits=transpiled.active_qubits,
        )
        db.add(transpilation)
        db.flush()

    session = models.AnalysisSession(
        circuit_id=circuit.id,
        device_id=snapshot_row.device_id,
        calibration_snapshot_id=snapshot_row.id,
        transpilation_id=transpilation.id,
        status="validated",
        owner_id=owner_id,
    )
    db.add(session)
    db.commit()
    db.refresh(session)
    return session


@router.get("")
def list_circuits(limit: int = 20, db: Session = Depends(get_db),
                  user: models.User = Depends(current_user)) -> list[dict]:
    """A simple forerunner of FR-16: circuit history. A user sees only the circuits they
    validated (other users may have submitted the same circuit); an admin sees them all."""
    limit = max(1, min(limit, 100))  # HLD 4.2: never return an unbounded list
    q = db.query(models.Circuit)
    if not has_role(user, "admin"):
        mine = db.query(models.AnalysisSession.circuit_id).filter(models.AnalysisSession.owner_id == user.id)
        q = q.filter(models.Circuit.id.in_(mine))
    circuits = q.order_by(models.Circuit.created_at.desc()).limit(limit).all()
    return [
        {
            "id": c.id,
            "circuit_hash": c.circuit_hash,
            "num_qubits": c.num_qubits,
            "num_clbits": c.num_clbits,
            "created_at": c.created_at.isoformat() if c.created_at else None,
            "features": {
                "depth": c.features.depth,
                "gate_count_total": c.features.gate_count_total,
                "two_qubit_gate_count": c.features.two_qubit_gate_count,
            }
            if c.features
            else None,
        }
        for c in circuits
    ]
