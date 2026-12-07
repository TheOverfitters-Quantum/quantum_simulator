"""FR-01..FR-05 istek/yanıt sözleşmeleri (Analiz Raporu 3.2, 4.3)."""
from typing import Optional

from pydantic import BaseModel, Field


class CircuitInput(BaseModel):
    """FR-01: Devre girişi. OpenQASM 3.0 birincil format (PR-03)."""

    qasm: str = Field(..., description="OpenQASM 3.0 (veya 2.0) devre metni.")
    device_id: Optional[str] = Field(
        None,
        description="Hedef cihaz (ör. fake_kolkata). Boşsa DEFAULT_DEVICE_ID kullanılır. "
        "Liste: GET /calibration/backends",
    )


class ValidationError_(BaseModel):
    """NFR-03: sistem çökmeden, satır/alan açıklamalı hata döner."""

    code: str
    message: str
    line: Optional[int] = None
    field: Optional[str] = None


class CircuitFeatures(BaseModel):
    """FR-04: mantıksal devrenin özellikleri (cihazdan bağımsız)."""

    num_qubits: int
    num_clbits: int
    depth: int
    gate_count_total: int
    single_qubit_gate_count: int
    two_qubit_gate_count: int
    multi_qubit_gate_count: int
    cx_count: int
    measurement_count: int


class TranspilationInfo(BaseModel):
    """FR-04/FR-05: cihaza uyarlanmış devre ve fiziksel qubit eşlemesi."""

    optimization_level: int
    seed_transpiler: int
    depth: int
    gate_count_total: int
    two_qubit_gate_count: int
    initial_layout: list[int] = Field(
        description="initial_layout[i]: mantıksal qubit i'nin yerleştiği fiziksel qubit."
    )
    final_layout: list[int] = Field(
        description="final_layout[i]: routing sonrası mantıksal qubit i'nin fiziksel qubiti."
    )
    active_qubits: list[int]


class CircuitValidationResult(BaseModel):
    """UC-01 sonucu. Geçersiz devrede HTTP 422 ile ``valid=false`` ve ``errors`` döner."""

    valid: bool
    circuit_hash: Optional[str] = None
    device_id: Optional[str] = None
    calibration_snapshot_id: Optional[str] = None
    features: Optional[CircuitFeatures] = None
    transpilation: Optional[TranspilationInfo] = None
    simulation_risk: Optional[str] = Field(
        None,
        description="low | medium | high — bilgilendirici; devre bu yüzden reddedilmez (KD-01).",
    )
    analysis_session_id: Optional[str] = None
    errors: list[ValidationError_] = []
