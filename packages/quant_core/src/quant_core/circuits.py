"""SS-04 Devre İşleme — ayrıştırma, doğrulama, özellik çıkarımı, cihaza transpile.

Qubit sınırı sabit değildir (KD-01): devre seçilen cihaza sığmalı ve coupling-map
üzerinde eşlenebilmelidir. Simülasyon maliyeti için devre reddedilmez, yalnızca
``simulation_risk`` notu üretilir.

Hatalar ``CircuitError`` ile ve sabit bir ``code`` ile bildirilir; mümkünse satır
numarası da taşır (FR-02, NFR-03).
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import re
from dataclasses import dataclass, field
from typing import Optional

from qiskit import QuantumCircuit

# Hata kodları — API sözleşmesinin parçası, değiştirmeyin.
PARSE_ERROR = "PARSE_ERROR"
NO_MEASUREMENT = "NO_MEASUREMENT"
UNKNOWN_DEVICE = "UNKNOWN_DEVICE"
CAPACITY_EXCEEDED = "CAPACITY_EXCEEDED"
MAPPING_ERROR = "MAPPING_ERROR"

# Ölçüm, bariyer vb. kapı sayılmaz.
_NON_GATE_OPS = {"measure", "barrier", "reset", "delay"}
_CX_NAMES = {"cx", "cnot"}

# Simülasyon maliyeti eşikleri (KD-01). Gürültülü simülasyon için her ek qubit
# yoğunluk matrisi belleğini ~4 kat artırır.
SIM_RISK_LOW_MAX = 15
SIM_RISK_MEDIUM_MAX = 25

DEFAULT_OPTIMIZATION_LEVEL = 1
DEFAULT_SEED_TRANSPILER = 1234

_VERSION_RE = re.compile(r"^\s*OPENQASM\s+(\d+)(?:\.(\d+))?\s*;", re.MULTILINE)
# "line 5:0 ...", "<input>:5,0: ..." veya "4,0: ..." biçimlerindeki satır bilgisi.
_LINE_RES = (
    re.compile(r"line (\d+):\d+"),
    re.compile(r"(?:^|:)(\d+),\d+:"),
)


class CircuitError(Exception):
    def __init__(self, code: str, message: str, line: Optional[int] = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.line = line


@dataclass(frozen=True)
class LogicalFeatures:
    """FR-04: kullanıcının yazdığı (transpile öncesi) devrenin özellikleri."""

    num_qubits: int
    num_clbits: int
    depth: int
    gate_count_total: int
    single_qubit_gate_count: int
    two_qubit_gate_count: int
    multi_qubit_gate_count: int
    cx_count: int
    measurement_count: int


@dataclass(frozen=True)
class TranspileResult:
    """FR-04/FR-05: cihaza uyarlanmış devre ve fiziksel qubit eşlemesi."""

    device_id: str
    optimization_level: int
    seed_transpiler: int
    depth: int
    gate_count_total: int
    two_qubit_gate_count: int
    # initial_layout[i]: mantıksal qubit i'nin başlangıçta yerleştiği fiziksel qubit.
    initial_layout: list[int]
    # final_layout[i]: routing (SWAP) sonrası mantıksal qubit i'nin bulunduğu fiziksel qubit.
    final_layout: list[int]
    # Herhangi bir işlemin dokunduğu fiziksel qubitler (routing ara qubitleri dahil).
    active_qubits: list[int]
    circuit: QuantumCircuit = field(repr=False, compare=False)
    # measured_qubits[c]: klasik bit c'ye ölçülen fiziksel qubit (ölçülmüyorsa None).
    measured_qubits: list[Optional[int]] = field(default_factory=list)
    # Yönsüz kuplör ("a-b", a<b) başına iki-qubit kapı sayısı.
    edge_counts: dict[str, int] = field(default_factory=dict)


def _find_line(text: str) -> Optional[int]:
    for pattern in _LINE_RES:
        match = pattern.search(text)
        if match:
            return int(match.group(1))
    return None


def parse_qasm(qasm_text: str) -> QuantumCircuit:
    """OpenQASM 3.0 (birincil, PR-03) veya 2.0 metnini ayrıştırır.

    Sürüm başlığına bakarak doğru parser seçilir; yanlış parser'ı denemek gerçek
    hatayı alakasız bir mesajla gizlerdi.
    """
    match = _VERSION_RE.search(qasm_text)
    if match is None:
        raise CircuitError(
            PARSE_ERROR,
            "OPENQASM sürüm başlığı bulunamadı (ör. 'OPENQASM 3.0;' veya 'OPENQASM 2.0;').",
            line=1,
        )
    major = int(match.group(1))

    # qasm3 sözdizimi hataları ANTLR tarafından stderr'e yazılır ve istisna yalnızca
    # "parse failed" der; satır bilgisini kaybetmemek için stderr'i yakalıyoruz.
    captured = io.StringIO()
    try:
        with contextlib.redirect_stderr(captured):
            if major == 3:
                from qiskit import qasm3

                return qasm3.loads(qasm_text)
            if major == 2:
                return QuantumCircuit.from_qasm_str(qasm_text)
    except Exception as exc:  # noqa: BLE001 — kullanıcı girdisi, tüm parser hataları
        detail = captured.getvalue().strip() or str(exc)
        detail = detail.strip().strip('"')
        raise CircuitError(
            PARSE_ERROR, f"Devre ayrıştırılamadı: {detail}", line=_find_line(detail)
        ) from exc
    raise CircuitError(PARSE_ERROR, f"Desteklenmeyen OpenQASM sürümü: {major}.", line=1)


def circuit_hash(qasm_text: str) -> str:
    """FR-01: aynı devre metni (boşluk farkları hariç) → aynı hash."""
    normalized = "\n".join(
        line.strip() for line in qasm_text.strip().splitlines() if line.strip()
    )
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _gate_arity_counts(qc: QuantumCircuit) -> tuple[int, int, int]:
    single = two = multi = 0
    for instruction in qc.data:
        if instruction.operation.name in _NON_GATE_OPS:
            continue
        arity = len(instruction.qubits)
        if arity == 1:
            single += 1
        elif arity == 2:
            two += 1
        elif arity > 2:
            multi += 1
    return single, two, multi


def extract_features(qc: QuantumCircuit) -> LogicalFeatures:
    """FR-04: mantıksal devre özellikleri.

    İki-qubit sayımı her talimat için ayrı yapılır; aynı adlı kapının bir örneği
    2 qubitliyse tüm örneklerini saymak gibi bir kısayol yoktur.
    """
    single, two, multi = _gate_arity_counts(qc)
    ops = qc.count_ops()
    return LogicalFeatures(
        num_qubits=qc.num_qubits,
        num_clbits=qc.num_clbits,
        depth=qc.depth(),
        gate_count_total=single + two + multi,
        single_qubit_gate_count=single,
        two_qubit_gate_count=two,
        multi_qubit_gate_count=multi,
        cx_count=sum(ops.get(name, 0) for name in _CX_NAMES),
        measurement_count=ops.get("measure", 0),
    )


def require_measurement(qc: QuantumCircuit) -> None:
    if qc.count_ops().get("measure", 0) == 0:
        raise CircuitError(
            NO_MEASUREMENT,
            "Devrede ölçüm (measure) yok; analiz için en az bir ölçüm gerekir.",
        )


def transpile_for_device(
    qc: QuantumCircuit,
    backend,
    optimization_level: int = DEFAULT_OPTIMIZATION_LEVEL,
    seed_transpiler: int = DEFAULT_SEED_TRANSPILER,
) -> TranspileResult:
    """FR-03 + FR-05: cihaza sığma ve eşleme kontrolü, ardından transpile.

    Sabit seed ile aynı devre + aynı cihaz → aynı eşleme (NFR-10).
    """
    from qiskit import transpile

    if qc.num_qubits > backend.num_qubits:
        raise CircuitError(
            CAPACITY_EXCEEDED,
            f"Devre {qc.num_qubits} qubit gerektiriyor; '{backend.name}' cihazında "
            f"{backend.num_qubits} qubit var. Daha büyük bir cihaz seçin.",
        )
    try:
        transpiled = transpile(
            qc,
            backend,
            optimization_level=optimization_level,
            seed_transpiler=seed_transpiler,
        )
    except Exception as exc:  # noqa: BLE001 — Qiskit transpiler hataları geniş bir aile
        raise CircuitError(
            MAPPING_ERROR,
            f"Devre '{backend.name}' cihazının bağlantı yapısına eşlenemedi: {exc}",
        ) from exc

    single, two, multi = _gate_arity_counts(transpiled)
    active = sorted(
        {
            transpiled.find_bit(q).index
            for instruction in transpiled.data
            if instruction.operation.name not in {"barrier", "delay"}
            for q in instruction.qubits
        }
    )
    measured: list[Optional[int]] = [None] * transpiled.num_clbits
    edge_counts: dict[str, int] = {}
    for instruction in transpiled.data:
        if instruction.operation.name == "measure":
            clbit = transpiled.find_bit(instruction.clbits[0]).index
            measured[clbit] = transpiled.find_bit(instruction.qubits[0]).index
        elif len(instruction.qubits) == 2 and instruction.operation.name not in {"barrier", "delay"}:
            a, b = sorted(transpiled.find_bit(q).index for q in instruction.qubits)
            edge_counts[f"{a}-{b}"] = edge_counts.get(f"{a}-{b}", 0) + 1
    layout = transpiled.layout
    return TranspileResult(
        device_id=backend.name,
        optimization_level=optimization_level,
        seed_transpiler=seed_transpiler,
        depth=transpiled.depth(),
        gate_count_total=single + two + multi,
        two_qubit_gate_count=two,
        initial_layout=list(layout.initial_index_layout(filter_ancillas=True)) if layout else list(range(qc.num_qubits)),
        final_layout=list(layout.final_index_layout(filter_ancillas=True)) if layout else list(range(qc.num_qubits)),
        active_qubits=active,
        measured_qubits=measured,
        edge_counts=dict(sorted(edge_counts.items())),
        circuit=transpiled,
    )


def physical_ops(transpiled: QuantumCircuit) -> list[list]:
    """Transpile edilmiş devrenin kapı listesi: ``[ad, [fiziksel qubitler], [parametreler]]``.

    Bariyer ve gecikme atlanır; ölçümde parametre yerine klasik bit verilir
    (``["measure", [q], [clbit]]``). Qiskit'e bağımlı olmayan ML kodu (GNN) devre
    grafını bundan kurar.
    """
    ops = []
    for inst in transpiled.data:
        name = inst.operation.name
        if name in {"barrier", "delay"}:
            continue
        qubits = [transpiled.find_bit(q).index for q in inst.qubits]
        if name == "measure":
            extra = [transpiled.find_bit(inst.clbits[0]).index]
        else:
            extra = []
            for p in inst.operation.params:
                try:
                    extra.append(round(float(p), 10))
                except (TypeError, ValueError):
                    extra.append(0.0)
        ops.append([name, qubits, extra])
    return ops


def simulation_risk(num_qubits: int) -> str:
    """Bilgilendirici maliyet notu; devre bu yüzden reddedilmez (KD-01)."""
    if num_qubits <= SIM_RISK_LOW_MAX:
        return "low"
    if num_qubits <= SIM_RISK_MEDIUM_MAX:
        return "medium"
    return "high"
