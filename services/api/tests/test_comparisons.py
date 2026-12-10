"""KD-13 device comparison: one circuit, several devices, ranked by the model."""
from datetime import datetime, timedelta, timezone

import pytest

from app import models
from app.jobs import SIMULATION_QUEUE
from tests.test_api import ghz_qasm
from tests.test_models import registration

GHZ4 = ghz_qasm(4)
DEVICES = ["fake_manila", "fake_lima", "fake_kolkata"]


@pytest.fixture()
def model(client):
    body = registration()
    body["training"]["devices"] = ["fake_manila", "fake_quito"]
    mv = client.post("/models", json=body).json()
    assert client.post(f"/models/{mv['id']}/publish").status_code == 200
    return mv


def start(client, devices=DEVICES, qasm=GHZ4, **kw):
    return client.post("/comparisons", json={"qasm": qasm, "device_ids": devices, **kw})


def finish(session_factory, comparison_id, numbers: dict, failed=(), domains=None):
    """Leave the comparison's jobs as a worker would: device -> (predicted, baseline, expected error)."""
    t0 = datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc)
    with session_factory() as db:
        jobs = db.query(models.SimulationJob).filter_by(comparison_id=comparison_id).all()
        for i, job in enumerate(jobs):
            device = job.analysis_session.device_id
            job.started_at, job.finished_at, job.attempts = t0, t0 + timedelta(seconds=i + 1), 1
            if device in failed:
                job.status, job.error_code = "failed", "SIMULATION_TOO_LARGE"
                continue
            pred, base, err = numbers[device]
            job.status = "succeeded"
            job.metrics = {
                "prediction_vs_ideal": {"tvd": pred}, "baseline_vs_ideal": {"tvd": base},
                "prediction": {"expected_error_tvd": err, "upper_bound_tvd": 2 * err, "reliability": 0.5,
                               "domain": (domains or {}).get(device)},
            }
        db.commit()


def test_start_queues_one_job_per_device(client, model, queue, session_factory):
    r = start(client, DEVICES + ["fake_lima"], shots=2000)
    assert r.status_code == 202, r.text
    view = r.json()
    assert view["status"] == "queued" and view["progress"] == {"total": 3, "finished": 0}
    assert view["summary"] == ["Karşılaştırma sürüyor: 0/3 cihaz bitti."]
    assert view["ranking"] == [] and view["excluded"] == []
    assert [d["device_id"] for d in view["devices"]] == DEVICES
    assert view["model"]["id"] == model["id"] and view["circuit"]["num_qubits"] == 4
    queued = queue.client.lrange(SIMULATION_QUEUE, 0, -1)
    assert sorted(queued) == sorted(d["job_id"] for d in view["devices"])
    with session_factory() as db:
        jobs = db.query(models.SimulationJob).filter_by(comparison_id=view["id"]).all()
        # only the device differs between the jobs
        assert {(tuple(j.kinds), j.shots, j.seed, j.model_version_id, j.owner_id) for j in jobs} == {
            (("baseline", "ideal", "prediction"), 2000, view["seed"], model["id"], client.user_id)}
        assert len({j.analysis_session_id for j in jobs}) == 3
    # the jobs are ordinary jobs of the user: their own reports work as usual
    assert client.get(f"/simulations/{view['devices'][0]['job_id']}").status_code == 200


def test_ranking_and_summary(client, model, session_factory):
    view = start(client).json()
    finish(session_factory, view["id"], {
        # kolkata best; lima within the prediction errors of kolkata; manila clearly worse.
        # by reported calibration alone manila would look best.
        "fake_kolkata": (0.040, 0.060, 0.010),
        "fake_lima": (0.050, 0.070, 0.010),
        "fake_manila": (0.120, 0.030, 0.010),
    })
    view = client.get(f"/comparisons/{view['id']}").json()
    assert view["status"] == "succeeded" and view["progress"]["finished"] == 3
    assert view["ranking"] == ["fake_kolkata", "fake_lima", "fake_manila"]
    rows = {d["device_id"]: d for d in view["devices"]}
    assert [d["device_id"] for d in view["devices"]] == view["ranking"]
    assert rows["fake_lima"]["distinguishable_from_best"] is False
    assert rows["fake_manila"]["distinguishable_from_best"] is True
    assert rows["fake_manila"]["baseline_rank"] == 1 and rows["fake_kolkata"]["baseline_rank"] == 2
    assert rows["fake_manila"]["device_seen_in_training"] and not rows["fake_kolkata"]["device_seen_in_training"]
    assert rows["fake_kolkata"]["num_qubits"] == 27 and rows["fake_kolkata"]["transpiled"]["depth"]
    summary = " ".join(view["summary"])
    assert "En az bozulma beklenen cihaz: fake_kolkata." in summary
    assert "beklenen hatasından küçük: fake_lima." in summary
    # manila looks best by reported calibration but is clearly worse in the prediction
    assert "en iyi cihaz fake_manila görünürdü; modelin tahmininde bu cihaz birinciden belirgin biçimde kötü" in summary
    assert "2/3 cihaz modelin eğitim verisinde yok (fake_kolkata, fake_lima)" in summary
    assert view["finished_at"]

    pdf = client.get(f"/comparisons/{view['id']}/report.pdf")
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")
    assert pdf.headers["content-type"] == "application/pdf"
    assert client.get(f"/comparisons/{view['id']}/report.pdf").content == pdf.content  # deterministic


def test_clear_winner(client, model, session_factory):
    view = start(client, ["fake_manila", "fake_lima"]).json()
    finish(session_factory, view["id"], {"fake_manila": (0.02, 0.02, 0.005), "fake_lima": (0.09, 0.08, 0.005)})
    summary = client.get(f"/comparisons/{view['id']}").json()["summary"]
    assert any("tahmin belirsizliğinin ötesinde daha iyi" in line for line in summary)
    assert not any("baseline" in line for line in summary)


def test_baseline_best_within_the_uncertainty(client, model, session_factory):
    view = start(client, ["fake_manila", "fake_lima"]).json()
    finish(session_factory, view["id"], {"fake_manila": (0.050, 0.08, 0.01), "fake_lima": (0.060, 0.05, 0.01)})
    summary = client.get(f"/comparisons/{view['id']}").json()["summary"]
    assert ("Bildirilen kalibrasyona göre (baseline) en iyi görünen cihaz fake_lima; "
            "modelin tahmininde bu cihaz birinciden ayırt edilemiyor.") in summary


def test_devices_the_circuit_does_not_fit(client, model):
    r = start(client, ["fake_manila", "fake_kolkata"], qasm=ghz_qasm(6))
    assert r.status_code == 202
    view = r.json()
    assert [d["device_id"] for d in view["devices"]] == ["fake_kolkata"]
    assert view["excluded"][0]["device_id"] == "fake_manila" and view["excluded"][0]["code"] == "CAPACITY_EXCEEDED"
    r = start(client, ["fake_manila", "fake_lima"], qasm=ghz_qasm(6))
    assert r.status_code == 422 and r.json()["detail"]["code"] == "NO_DEVICE_FITS"
    assert set(r.json()["detail"]["excluded"]) == {"fake_manila", "fake_lima"}


def test_partial_failure(client, model, session_factory):
    view = start(client, ["fake_manila", "fake_lima"]).json()
    finish(session_factory, view["id"], {"fake_manila": (0.02, 0.02, 0.005)}, failed=("fake_lima",))
    view = client.get(f"/comparisons/{view['id']}").json()
    assert view["status"] == "partial" and view["ranking"] == ["fake_manila"]
    assert "İş başarısız oldu: fake_lima (SIMULATION_TOO_LARGE)." in view["summary"]
    assert client.get(f"/comparisons/{view['id']}/report.pdf").status_code == 200


def test_request_errors(client):
    r = start(client)
    assert r.status_code == 409 and r.json()["detail"]["code"] == "NO_PUBLISHED_MODEL"
    assert start(client, ["fake_manila"]).status_code == 422  # one device
    assert start(client, ["fake_manila", "fake_manila"]).json()["detail"]["code"] == "TOO_FEW_DEVICES"
    r = start(client, ["fake_manila", "fake_nope"])
    assert r.status_code == 422 and r.json()["detail"]["devices"] == ["fake_nope"]
    r = start(client, qasm="OPENQASM 2.0;\nqreg q[2];\nh q[0];\n")
    assert r.status_code == 422 and r.json()["detail"]["field"] == "qasm"
    assert start(client, [f"d{i}" for i in range(11)]).status_code == 422


def test_pdf_waits_for_the_jobs(client, model):
    view = start(client).json()
    r = client.get(f"/comparisons/{view['id']}/report.pdf")
    assert r.status_code == 409 and r.json()["detail"]["code"] == "COMPARISON_NOT_FINISHED"


def test_comparisons_are_private(client, model, login):
    view = start(client).json()
    other, admin = login("user"), login("admin")
    for path in ("", "/report.pdf"):
        assert other.get(f"/comparisons/{view['id']}{path}").status_code == 404
    assert other.get("/comparisons").json() == []
    assert [c["id"] for c in client.get("/comparisons").json()] == [view["id"]]
    assert client.get("/comparisons").json()[0]["device_ids"] == DEVICES
    assert admin.get(f"/comparisons/{view['id']}").status_code == 200
    assert other.get(f"/simulations/{view['devices'][0]['job_id']}").status_code == 404


def test_out_of_domain_devices_are_named(client, model, session_factory):
    """KD-16: a device outside the model's training domain is named with the reason."""
    view = start(client).json()
    finish(session_factory, view["id"], {
        "fake_kolkata": (0.040, 0.060, 0.010),
        "fake_lima": (0.050, 0.070, 0.010),
        "fake_manila": (0.120, 0.030, 0.010),
    }, domains={
        "fake_kolkata": {"device": "larger", "circuit": "larger", "in_domain": False,
                         "correction": "twin", "bound": "device"},
        "fake_lima": {"device": "unseen", "circuit": "in_range", "in_domain": True,
                      "correction": "twin_gbm", "bound": "run"},
    })
    view = client.get(f"/comparisons/{view['id']}").json()
    rows = {d["device_id"]: d for d in view["devices"]}
    assert rows["fake_kolkata"]["domain"]["correction"] == "twin" and rows["fake_manila"]["domain"] is None
    summary = " ".join(view["summary"])
    assert ("1/3 cihazda tahmin modelin eğitim alanının dışında: fake_kolkata (cihaz, eğitimdeki cihazlardan "
            "daha çok qubitli, devre, eğitimdeki devrelerden daha çok qubitli)") in summary
    # the in-domain unseen device keeps the ordinary note; kolkata is not repeated there
    assert "1/3 cihaz modelin eğitim verisinde yok (fake_lima)" in summary
    assert client.get(f"/comparisons/{view['id']}/report.pdf").status_code == 200
