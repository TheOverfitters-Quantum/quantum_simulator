"""Analysis report of a finished job (FR-12) and its JSON export (FR-17).

One report per succeeded job: the circuit, the device and the calibration of the
physical qubits it used, the transpilation, the distributions, the metrics (FR-11),
the prediction with its uncertainty (FR-09/10) and everything needed to reproduce it
(seeds, shots, hashes, library and model versions).

The report is built only from stored data, so the same job always gives the same
report (``generated_at`` is the job's finish time, not the request time). User-facing
text (``summary``, notes) is Turkish, like the rest of the documentation.

There is no real-hardware column: the platform runs no device (KD-07) and synthetic
references exist only in the datasets (KD-04); ``reference`` says so explicitly.
"""
from __future__ import annotations

from statistics import median
from typing import Optional

from sqlalchemy.orm import Session

from app import models
from quant_core import storage

REPORT_FORMAT_VERSION = "1"
PLATFORM = "Kuantum Simülatör Platformu"
KIND_LABELS = {"ideal": "İdeal", "baseline": "Baseline", "prediction": "Tahmin"}
REFERENCE_NOTE = (
    "Gerçek donanım çalıştırması yok (KD-07). Sentetik referans yalnızca eğitim/değerlendirme "
    "veri setlerinde üretilir (KD-04); kullanıcı devreleri için tahmin ve belirsizliği verilir."
)


class ReportError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def _iso(dt) -> Optional[str]:
    return dt.isoformat() if dt is not None else None


def _calibration(snapshot: models.CalibrationSnapshot, active: list[int]) -> dict:
    used = set(active)
    qubits = [
        {"qubit": q.qubit, "t1_us": q.t1_us, "t2_us": q.t2_us, "readout_error": q.readout_error,
         "prob_meas0_prep1": q.prob_meas0_prep1, "prob_meas1_prep0": q.prob_meas1_prep0}
        for q in snapshot.qubits if q.qubit in used
    ]
    couplers = sorted(
        ({"gate": g.gate, "qubits": list(g.qubits), "error": g.error, "duration_ns": g.duration_ns}
         for g in snapshot.gates
         if len(g.qubits) == 2 and set(g.qubits) <= used),
        key=lambda g: (g["qubits"], g["gate"]),
    )

    def med(values):
        values = [v for v in values if v is not None]
        return median(values) if values else None

    return {
        "snapshot_id": snapshot.id,
        "source": snapshot.source,
        "calibrated_at": _iso(snapshot.calibrated_at),
        "checksum": snapshot.checksum,
        "num_qubits": snapshot.num_qubits,
        "basis_gates": snapshot.basis_gates,
        "used_qubits": qubits,
        "used_couplers": couplers,
        "medians_used": {
            "t1_us": med(q["t1_us"] for q in qubits),
            "t2_us": med(q["t2_us"] for q in qubits),
            "readout_error": med(q["readout_error"] for q in qubits),
            "two_qubit_error": med(c["error"] for c in couplers),
        },
    }


def _model(db: Session, job: models.SimulationJob, device_id: str) -> Optional[dict]:
    if not job.model_version_id:
        return None
    mv = db.get(models.ModelVersion, job.model_version_id)
    devices = list((mv.training or {}).get("devices") or []) if mv else []
    return {
        "id": job.model_version_id,
        "name": mv.name if mv else None,
        "version": mv.version if mv else None,
        "bundle_id": mv.bundle_id if mv else None,
        "status_now": mv.status if mv else None,
        "cv_tvd": (mv.metrics or {}).get("cv_tvd") if mv else None,
        "training_devices": devices,
        # leave-device-out is the main evaluation: an unseen device is the normal case
        "device_seen_in_training": device_id in devices,
    }


def domain_reasons(domain: Optional[dict]) -> list[str]:
    """Why a prediction falls outside the model's training domain (KD-16), in Turkish."""
    if not domain:
        return []
    reasons = []
    if domain.get("device") == "larger":
        reasons.append("cihaz, eğitimdeki cihazlardan daha çok qubitli")
    if domain.get("device") == "new_gate":
        reasons.append("cihazın 2-qubit kapısı eğitimdeki cihazlarda yok")
    if domain.get("circuit") == "larger":
        reasons.append("devre, eğitimdeki devrelerden daha çok qubitli")
    return reasons


def _summary(device_id: str, metrics: dict, model: Optional[dict]) -> list[str]:
    lines = []
    b = metrics.get("baseline_vs_ideal")
    if b:
        lines.append(
            f"Gürültü, {device_id} üzerinde çıktı dağılımını idealden TVD = {b['tvd']:.3f} kadar uzaklaştırıyor "
            "(baseline: cihazın bildirdiği kalibrasyonla Qiskit Aer)."
        )
    p = metrics.get("prediction")
    domain = (p or {}).get("domain")
    if p:
        coverage = round(100 * p["coverage_target"])
        if domain and domain.get("bound") == "device":
            lines.append(
                f"Model tahmininin beklenen hatası TVD ≈ {p['expected_error_tvd']:.3f}, ama bu devre boyutunda "
                "beklenen hata olduğundan küçük çıkıyor. Bu yüzden sınır olarak daha geniş olan cihaz düzeyindeki "
                f"sınır gösteriliyor: gerçek hatanın %{coverage} olasılıkla {p['upper_bound_tvd']:.3f} altında "
                "kalması beklenir."
            )
        else:
            lines.append(
                f"Model tahmininin beklenen hatası TVD ≈ {p['expected_error_tvd']:.3f}; gerçek hatanın "
                f"%{coverage} olasılıkla {p['upper_bound_tvd']:.3f} altında kalması beklenir "
                f"(cihaz düzeyinde garanti: {p['upper_bound_tvd_device']:.3f})."
            )
        lines.append(
            f"Güvenilirlik skoru {p['reliability']:.2f}: 1'e yakınsa tahmin örnekleme gürültüsü sınırında, "
            "0'a yakınsa model hatası baskın."
        )
        pb = metrics.get("prediction_vs_baseline")
        if pb:
            lines.append(f"Modelin düzeltmesi baseline dağılımını TVD = {pb['tvd']:.3f} kadar değiştiriyor.")
    adaptation = (p or {}).get("adaptation")
    if adaptation:
        lines.append(
            "Bu cihaz için, cihazda ölçülmüş devrelerle yapılmış bir uyarlama kullanıldı (KD-17): öğrenilmiş "
            "gürültü modelinin hata seviyesi bu cihaza göre ayarlandı ve tahmin uyarlanmış modelden geliyor."
        )
    reasons = domain_reasons(domain)
    if reasons:
        lines.append(
            "Bu tahmin modelin eğitim alanının dışında: " + "; ".join(reasons) + ". Burada yalnızca cihazın "
            "kalibrasyonundan hesaplanan öğrenilmiş gürültü modeli (twin) kullanıldı; eğitim cihazlarına "
            "uyarlanmış düzeltme katmanı kapatıldı (KD-16)."
        )
    elif model and not model["device_seen_in_training"]:
        lines.append("Bu cihaz modelin eğitim verisinde yok; tahmin görülmemiş cihaza genellemedir.")
    return lines


def build_report(db: Session, store: storage.ObjectStore, job_id: str) -> dict:
    job = db.get(models.SimulationJob, job_id)
    if job is None:
        raise ReportError(404, "JOB_NOT_FOUND", f"No simulation job {job_id}")
    if job.status != "succeeded":
        raise ReportError(409, "JOB_NOT_FINISHED", f"Job is {job.status}")
    session = job.analysis_session
    circuit, tr, snap = session.circuit, session.transpilation, session.calibration_snapshot
    info = job.info or {}
    distributions, artifacts = {}, {}
    for kind, ref in sorted((job.results or {}).items()):
        try:
            distributions[kind] = storage.get_json(store, ref["key"], expected_sha256=ref["sha256"])
        except storage.ObjectNotFound:
            raise ReportError(410, "RESULT_MISSING", f"Stored {kind} distribution is gone")
        except storage.IntegrityError:
            raise ReportError(500, "RESULT_CORRUPTED", f"Stored {kind} distribution failed its hash check")
        artifacts[kind] = {"uri": ref["uri"], "sha256": ref["sha256"], "num_outcomes": ref.get("num_outcomes")}
    features = circuit.features
    metrics = job.metrics or {}
    model = _model(db, job, session.device_id)
    return {
        "report": {
            "format_version": REPORT_FORMAT_VERSION,
            "platform": PLATFORM,
            "job_id": job.id,
            "generated_at": _iso(job.finished_at),
        },
        "summary": _summary(session.device_id, metrics, model),
        "circuit": {
            "circuit_hash": circuit.circuit_hash,
            "num_qubits": circuit.num_qubits,
            "num_clbits": circuit.num_clbits,
            "features": {
                k: getattr(features, k) for k in (
                    "depth", "gate_count_total", "single_qubit_gate_count", "two_qubit_gate_count",
                    "multi_qubit_gate_count", "cx_count", "measurement_count")
            } if features else None,
            "qasm": circuit.qasm_text,
        },
        "device": {"device_id": session.device_id, "calibration": _calibration(snap, list(tr.active_qubits))},
        "transpilation": {
            "optimization_level": tr.optimization_level,
            "seed_transpiler": tr.seed_transpiler,
            "depth": tr.depth,
            "gate_count_total": tr.gate_count_total,
            "two_qubit_gate_count": tr.two_qubit_gate_count,
            "initial_layout": tr.initial_layout,
            "final_layout": tr.final_layout,
            "active_qubits": tr.active_qubits,
            "layout_matches_session": info.get("layout_matches_session"),
        },
        "job": {
            "kinds": job.kinds,
            "shots": job.shots,
            "seed": job.seed,
            "attempts": job.attempts,
            "created_at": _iso(job.created_at),
            "started_at": _iso(job.started_at),
            "finished_at": _iso(job.finished_at),
            "elapsed_s": info.get("elapsed_s"),
            "timings_s": info.get("timings_s"),
            "worker_id": info.get("worker_id"),
            "versions": info.get("versions"),
        },
        "model": model,
        "metrics": metrics,
        "distributions": distributions,
        "artifacts": artifacts,
        "reference": {"available": False, "note": REFERENCE_NOTE},
    }


def top_outcomes(report: dict, k: int = 12) -> list[tuple[str, dict[str, float]]]:
    """The k most likely bitstrings across all distributions, with each kind's probability."""
    dists = {kind: d["probs"] for kind, d in report["distributions"].items()}
    score: dict[str, float] = {}
    for probs in dists.values():
        for bits, p in probs.items():
            score[bits] = max(score.get(bits, 0.0), p)
    best = sorted(score, key=lambda b: (-score[b], b))[:k]
    return [(b, {kind: dists[kind].get(b, 0.0) for kind in dists}) for b in best]
