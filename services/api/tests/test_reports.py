"""FR-12 report and FR-17 export (JSON, PDF) of a finished job."""
from datetime import datetime, timezone

import pytest

from app import models
from quant_core.storage import put_json

from tests.test_models import register
from tests.test_simulations import session_id


def dist(probs, shots=None, n=2):
    return {"format_version": "1", "bit_order": "qiskit", "num_bits": n, "shots": shots, "probs": probs}


@pytest.fixture()
def finished_job(client, session_factory, store):
    """A prediction job as a worker would leave it."""
    mv = register(client)
    client.post(f"/models/{mv['id']}/publish")
    sid = session_id(client)
    job_id = client.post("/simulations", json={
        "analysis_session_id": sid, "kinds": ["ideal", "baseline", "prediction"], "shots": 4096}).json()["id"]
    dists = {
        "ideal": dist({"00": 0.5, "11": 0.5}),
        "baseline": dist({"00": 0.48, "11": 0.46, "01": 0.03, "10": 0.03}, 4096),
        "prediction": dist({"00": 0.47, "11": 0.45, "01": 0.05, "10": 0.03}),
    }
    results = {}
    for kind, d in dists.items():
        ref = put_json(store, f"simulations/{job_id}/{kind}.json.gz", d)
        results[kind] = {"key": ref.key, "uri": ref.uri, "sha256": ref.sha256, "size": ref.size,
                         "num_outcomes": len(d["probs"]), "shots": d["shots"]}
    metrics = {
        "baseline_vs_ideal": {"tvd": 0.06, "jsd": 0.03, "mae": 0.03, "weighted_jaccard": 0.89},
        "prediction_vs_ideal": {"tvd": 0.08, "jsd": 0.04, "mae": 0.04, "weighted_jaccard": 0.85},
        "prediction_vs_baseline": {"tvd": 0.02, "jsd": 0.01, "mae": 0.01, "weighted_jaccard": 0.96},
        "prediction": {"expected_error_tvd": 0.035, "upper_bound_tvd": 0.073, "upper_bound_tvd_device": 0.14,
                       "coverage_target": 0.9, "reliability": 0.36, "model_shots": 4096},
    }
    with session_factory() as db:
        job = db.get(models.SimulationJob, job_id)
        job.status, job.attempts = "succeeded", 1
        job.started_at = datetime(2026, 12, 9, 10, 0, 0, tzinfo=timezone.utc)
        job.finished_at = datetime(2026, 12, 9, 10, 0, 2, tzinfo=timezone.utc)
        job.results, job.metrics = results, metrics
        job.info = {"layout_matches_session": True, "elapsed_s": 1.9, "worker_id": "w1",
                    "versions": {"qiskit": "2.6.3"}, "timings_s": {"baseline": 0.1}}
        db.commit()
    return job_id


def test_json_report(client, finished_job):
    r = client.get(f"/simulations/{finished_job}/report")
    assert r.status_code == 200 and "content-disposition" not in r.headers
    rep = r.json()
    assert rep["report"]["format_version"] == "1" and rep["report"]["generated_at"].startswith("2026-12-09T10:00:02")
    assert rep["device"]["device_id"] == "fake_manila" and rep["circuit"]["num_qubits"] == 2
    cal = rep["device"]["calibration"]
    used = sorted(q["qubit"] for q in cal["used_qubits"])
    assert used == sorted(rep["transpilation"]["active_qubits"]) and len(used) == 2
    assert cal["used_couplers"] and cal["medians_used"]["readout_error"] > 0
    assert set(rep["distributions"]) == {"ideal", "baseline", "prediction"}
    assert rep["model"]["version"] == 1 and rep["model"]["device_seen_in_training"] is False
    assert rep["reference"]["available"] is False
    text = " ".join(rep["summary"])
    assert "0.073" in text and "eğitim verisinde yok" in text
    # same job → same report; download adds a file name
    assert client.get(f"/simulations/{finished_job}/report").json() == rep
    d = client.get(f"/simulations/{finished_job}/report", params={"download": True})
    assert d.headers["content-disposition"] == f'attachment; filename="report-{finished_job}.json"'


def test_pdf_report(client, finished_job):
    r = client.get(f"/simulations/{finished_job}/report.pdf")
    assert r.status_code == 200 and r.headers["content-type"] == "application/pdf"
    assert r.content.startswith(b"%PDF-") and len(r.content) > 3000
    assert client.get(f"/simulations/{finished_job}/report.pdf").content == r.content  # deterministic


def test_pdf_without_a_unicode_font(client, finished_job, monkeypatch):
    from app import report_pdf

    report_pdf._fonts.cache_clear()
    monkeypatch.setattr(report_pdf, "FONT_CANDIDATES", [("/nonexistent.ttf", "/nonexistent.ttf")])
    monkeypatch.delenv("REPORT_FONT", raising=False)
    try:
        assert report_pdf._fonts()[2] is False
        r = client.get(f"/simulations/{finished_job}/report.pdf")
        assert r.status_code == 200 and r.content.startswith(b"%PDF-")
    finally:
        report_pdf._fonts.cache_clear()


def test_report_needs_a_finished_job(client):
    job_id = client.post("/simulations", json={"analysis_session_id": session_id(client)}).json()["id"]
    for path in ("report", "report.pdf"):
        r = client.get(f"/simulations/{job_id}/{path}")
        assert r.status_code == 409 and r.json()["detail"]["code"] == "JOB_NOT_FINISHED"
    assert client.get("/simulations/00000000-0000-0000-0000-000000000000/report").status_code == 404


def test_out_of_domain_prediction_is_explained(client, finished_job, session_factory):
    """KD-16: the summary says why the prediction is outside the training domain and
    that the wider device-level bound is shown."""
    with session_factory() as db:
        job = db.get(models.SimulationJob, finished_job)
        metrics = dict(job.metrics)
        metrics["prediction"] = {**metrics["prediction"], "upper_bound_tvd": 0.14, "domain": {
            "device": "new_gate", "circuit": "larger", "in_domain": False, "correction": "twin", "bound": "device"}}
        job.metrics = metrics
        db.commit()
    text = " ".join(client.get(f"/simulations/{finished_job}/report").json()["summary"])
    assert "cihaz düzeyindeki sınır gösteriliyor" in text and "0.140" in text
    assert "eğitim alanının dışında: cihazın 2-qubit kapısı eğitimdeki cihazlarda yok; devre" in text
    assert "eğitim verisinde yok" not in text
    assert client.get(f"/simulations/{finished_job}/report.pdf").status_code == 200


def test_adapted_prediction_is_explained(client, finished_job, session_factory):
    """KD-17: the summary says the device's adaptation was used."""
    with session_factory() as db:
        job = db.get(models.SimulationJob, finished_job)
        metrics = dict(job.metrics)
        metrics["prediction"] = {**metrics["prediction"], "adaptation": {"id": "x", "shift": [-0.2, -2.0]}}
        job.metrics = metrics
        db.commit()
    text = " ".join(client.get(f"/simulations/{finished_job}/report").json()["summary"])
    assert "cihazda ölçülmüş devrelerle yapılmış bir uyarlama kullanıldı (KD-17)" in text
