"""SS-05 Kalibrasyon — fake backend kaynağı (KD-02).

Qiskit'in fake provider'ındaki cihazlar, emekli IBM cihazlarının gerçek kalibrasyon
kayıtlarını taşır. Bu modül onları qubit ve kuplör bazında, kaynağı ve kalibrasyon
tarihi açıkça belirtilmiş bir snapshot'a dönüştürür.

İlkeler:
- Eksik alan uydurulmaz, ``None`` kalır (PKE-Plan K-02, Analiz A-02).
- ``calibrated_at`` backend'in kendi kalibrasyon tarihidir, verinin okunduğu an değil.
- Ortalamalar (``summary``) yalnızca gösterim içindir; ML qubit bazlı veriyi kullanır.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from functools import lru_cache
from statistics import fmean
from typing import Any, Optional

SOURCE_FAKE_BACKEND = "open-source-fake-backend"

# Kalibrasyon hatası taşımayan veya fiziksel kapı olmayan işlemler.
_NON_GATE_OPS = {"measure", "reset", "delay", "barrier"}
# Sanal (yazılımda uygulanan) veya kimlik kapıları: hata oranları 0 ya da başka bir
# kapının kopyası olduğundan ortalamaları çarpıtır.
_VIRTUAL_OPS = {"rz", "id"}


class UnknownDeviceError(LookupError):
    """İstenen cihaz kimliği fake provider'da yok."""

    def __init__(self, device_id: str):
        super().__init__(device_id)
        self.device_id = device_id


@dataclass(frozen=True)
class QubitCalibration:
    qubit: int
    t1_us: Optional[float]
    t2_us: Optional[float]
    frequency_ghz: Optional[float]
    readout_error: Optional[float]
    prob_meas0_prep1: Optional[float]
    prob_meas1_prep0: Optional[float]
    readout_length_ns: Optional[float]


@dataclass(frozen=True)
class GateCalibration:
    gate: str
    qubits: tuple[int, ...]
    error: Optional[float]
    duration_ns: Optional[float]


@dataclass(frozen=True)
class CalibrationSnapshot:
    device_id: str
    source: str
    num_qubits: int
    calibrated_at: Optional[datetime]
    basis_gates: tuple[str, ...]
    coupling_map: tuple[tuple[int, int], ...]
    qubits: tuple[QubitCalibration, ...]
    gates: tuple[GateCalibration, ...]

    @property
    def checksum(self) -> str:
        """İçerik özeti: aynı kalibrasyon → aynı checksum (HLD 3.7.4 tekrar kaydı engeli)."""
        payload = asdict(self)
        payload["calibrated_at"] = self.calibrated_at.isoformat() if self.calibrated_at else None
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def summary(self) -> dict[str, Any]:
        """Gösterim için cihaz özeti. Değer yoksa ``None`` döner, sıfır değil."""

        def _avg(values: list[float]) -> Optional[float]:
            return fmean(values) if values else None

        one_q = [
            g.error
            for g in self.gates
            if len(g.qubits) == 1
            and g.error is not None
            and g.gate not in _NON_GATE_OPS | _VIRTUAL_OPS
        ]
        two_q = [
            g.error
            for g in self.gates
            if len(g.qubits) == 2 and g.error is not None and g.gate not in _NON_GATE_OPS
        ]
        return {
            "avg_t1_us": _avg([q.t1_us for q in self.qubits if q.t1_us is not None]),
            "avg_t2_us": _avg([q.t2_us for q in self.qubits if q.t2_us is not None]),
            "avg_single_qubit_error": _avg(one_q),
            "avg_two_qubit_error": _avg(two_q),
            "max_two_qubit_error": max(two_q) if two_q else None,
            "avg_readout_error": _avg(
                [q.readout_error for q in self.qubits if q.readout_error is not None]
            ),
        }


@lru_cache(maxsize=1)
def _provider():
    from qiskit_ibm_runtime.fake_provider import FakeProviderForBackendV2

    return FakeProviderForBackendV2()


@lru_cache(maxsize=None)
def get_backend(device_id: str):
    """Fake backend nesnesi. Bilinmeyen kimlikte ``UnknownDeviceError``."""
    from qiskit.providers.exceptions import QiskitBackendNotFoundError

    try:
        return _provider().backend(device_id)
    except QiskitBackendNotFoundError as exc:
        raise UnknownDeviceError(device_id) from exc


def list_devices() -> list[dict[str, Any]]:
    """Kullanılabilir cihazlar, qubit sayısına göre sıralı."""
    return sorted(
        ({"device_id": b.name, "num_qubits": b.num_qubits} for b in _provider().backends()),
        key=lambda d: (d["num_qubits"], d["device_id"]),
    )


def _scaled(value: Optional[float], factor: float) -> Optional[float]:
    return value * factor if value is not None else None


@lru_cache(maxsize=None)
def get_snapshot(device_id: str) -> CalibrationSnapshot:
    """Cihazın qubit ve kuplör bazlı kalibrasyon snapshot'ı.

    Fake backend verisi statik olduğundan sonuç süreç içinde önbelleklenir.
    """
    from qiskit.circuit import CONTROL_FLOW_OP_NAMES

    backend = get_backend(device_id)
    target = backend.target
    props = backend.properties()

    qubit_props = getattr(target, "qubit_properties", None) or [None] * backend.num_qubits
    qubits = []
    for q in range(backend.num_qubits):
        tp = qubit_props[q]
        pp = props.qubit_property(q) if props is not None else {}

        def _prop(name: str) -> Optional[float]:
            item = pp.get(name)
            return item[0] if item is not None else None

        qubits.append(
            QubitCalibration(
                qubit=q,
                t1_us=_scaled(getattr(tp, "t1", None), 1e6),
                t2_us=_scaled(getattr(tp, "t2", None), 1e6),
                frequency_ghz=_scaled(getattr(tp, "frequency", None), 1e-9),
                readout_error=_prop("readout_error"),
                prob_meas0_prep1=_prop("prob_meas0_prep1"),
                prob_meas1_prep0=_prop("prob_meas1_prep0"),
                readout_length_ns=_scaled(_prop("readout_length"), 1e9),
            )
        )

    gates = []
    for op_name in sorted(target.operation_names):
        if op_name in {"delay", "barrier"}:
            continue
        for qargs, inst_props in (target[op_name] or {}).items():
            if qargs is None:  # kontrol akışı gibi qubit'e bağlı olmayan işlemler
                continue
            gates.append(
                GateCalibration(
                    gate=op_name,
                    qubits=tuple(qargs),
                    error=inst_props.error if inst_props is not None else None,
                    duration_ns=_scaled(
                        inst_props.duration if inst_props is not None else None, 1e9
                    ),
                )
            )

    coupling = target.build_coupling_map()
    edges = tuple(sorted(tuple(e) for e in coupling.get_edges())) if coupling else ()
    basis = tuple(
        sorted(
            name
            for name in target.operation_names
            if name not in _NON_GATE_OPS and name not in CONTROL_FLOW_OP_NAMES
        )
    )

    return CalibrationSnapshot(
        device_id=device_id,
        source=SOURCE_FAKE_BACKEND,
        num_qubits=backend.num_qubits,
        calibrated_at=props.last_update_date if props is not None else None,
        basis_gates=basis,
        coupling_map=edges,
        qubits=tuple(qubits),
        gates=tuple(gates),
    )

