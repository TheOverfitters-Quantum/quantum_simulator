"""SS-10 simulation jobs: API side (the worker side is tested in services/worker)."""
from datetime import datetime, timezone

from app import models
from app.jobs import SIMULATION_QUEUE, JobQueue
from app.routers.simulations import default_seed
from quant_core.storage import put_json

from tests.test_api import BELL


def session_id(client) -> str:
    r = client.post("/circuits/validate", json={"qasm": BELL, "device_id": "fake_manila"})
    return r.json()["analysis_session_id"]


def test_start_enqueues_a_queued_job(client, queue):
    sid = session_id(client)
    r = client.post("/simulations", json={"analysis_session_id": sid, "kinds": ["baseline", "ideal", "ideal"]})
    assert r.status_code == 202, r.text
    job = r.json()
    assert job["status"] == "queued" and job["attempts"] == 0 and job["enqueued_at"]
    assert job["kinds"] == ["baseline", "ideal"] and job["shots"] == 4096
    assert job["seed"] == default_seed(sid)  # same request → same seed → same result
    assert queue.client.lrange(SIMULATION_QUEUE, 0, -1) == [job["id"]]
    assert client.get(f"/simulations/{job['id']}").json()["id"] == job["id"]
    assert [j["id"] for j in client.get("/simulations", params={"analysis_session_id": sid}).json()] == [job["id"]]


def test_start_validation(client):
    sid = session_id(client)
    r = client.post("/simulations", json={"analysis_session_id": "00000000-0000-0000-0000-000000000000"})
    assert r.status_code == 404 and r.json()["detail"]["code"] == "SESSION_NOT_FOUND"
    for bad in ({"kinds": ["reference"]}, {"kinds": []}, {"shots": 0}, {"shots": 10**6}, {"seed": -1}):
        assert client.post("/simulations", json={"analysis_session_id": sid, **bad}).status_code == 422


def test_queue_outage_leaves_job_for_the_reaper(client):
    class Down:
        def lpush(self, *a):
            raise ConnectionError("redis down")

    from app.jobs import get_queue
    from app.main import app

    app.dependency_overrides[get_queue] = lambda: JobQueue(Down())
    r = client.post("/simulations", json={"analysis_session_id": session_id(client)})
    assert r.status_code == 202 and r.json()["status"] == "queued" and r.json()["enqueued_at"] is None


def test_result_after_success(client, session_factory, store):
    sid = session_id(client)
    job_id = client.post("/simulations", json={"analysis_session_id": sid}).json()["id"]
    r = client.get(f"/simulations/{job_id}/result")
    assert r.status_code == 409 and r.json()["detail"]["code"] == "JOB_NOT_FINISHED"

    # what a worker leaves behind
    dist = {"format_version": "1", "bit_order": "qiskit", "num_bits": 2, "shots": None,
            "probs": {"00": 0.5, "11": 0.5}}
    ref = put_json(store, f"simulations/{job_id}/ideal.json.gz", dist)
    with session_factory() as db:
        job = db.get(models.SimulationJob, job_id)
        job.status, job.finished_at = "succeeded", datetime.now(timezone.utc)
        job.results = {"ideal": {"key": ref.key, "uri": ref.uri, "sha256": ref.sha256, "size": ref.size}}
        job.metrics = {"baseline_vs_ideal": {"tvd": 0.03}}
        db.commit()
    body = client.get(f"/simulations/{job_id}/result").json()
    assert body["device_id"] == "fake_manila" and body["distributions"]["ideal"]["probs"] == {"00": 0.5, "11": 0.5}
    assert body["metrics"]["baseline_vs_ideal"]["tvd"] == 0.03

    store.put_bytes(ref.key, b"tampered")
    r = client.get(f"/simulations/{job_id}/result")
    assert r.status_code == 500 and r.json()["detail"]["code"] == "RESULT_CORRUPTED"
    store.delete(ref.key)
    assert client.get(f"/simulations/{job_id}/result").status_code == 410


def test_readiness(client):
    r = client.get("/readiness")
    assert r.status_code == 200 and r.json()["checks"] == {"database": "ok", "queue": "ok", "object_store": "ok"}


def test_readiness_reports_a_dead_queue(client):
    from app.jobs import get_queue
    from app.main import app

    class Down:
        def ping(self):
            raise ConnectionError

    app.dependency_overrides[get_queue] = lambda: JobQueue(Down())
    r = client.get("/readiness")
    assert r.status_code == 503 and r.json()["checks"]["queue"] == "unavailable"


# --- prediction jobs (FR-09/10) ------------------------------------------------


def test_prediction_pins_the_published_model(client):
    from tests.test_models import register

    sid = session_id(client)
    r = client.post("/simulations", json={"analysis_session_id": sid, "kinds": ["prediction"]})
    assert r.status_code == 409 and r.json()["detail"]["code"] == "NO_PUBLISHED_MODEL"
    assert client.get("/readiness").json()["prediction_model"] is None

    v1, v2 = register(client), register(client)
    client.post(f"/models/{v1['id']}/publish")
    job = client.post("/simulations", json={"analysis_session_id": sid, "kinds": ["prediction", "baseline"]}).json()
    assert job["model_version_id"] == v1["id"] and job["kinds"] == ["baseline", "prediction"]
    assert client.get("/readiness").json()["prediction_model"]["version"] == 1

    # publishing v2 later does not change what the queued job will use
    client.post(f"/models/{v2['id']}/publish", json={"force": True})
    assert client.get(f"/simulations/{job['id']}").json()["model_version_id"] == v1["id"]
    # an archived version can still be asked for explicitly (comparison, rollback check)
    pinned = client.post("/simulations", json={"analysis_session_id": sid, "kinds": ["prediction"],
                                               "model_version_id": v1["id"]})
    assert pinned.status_code == 202 and pinned.json()["model_version_id"] == v1["id"]


def test_prediction_model_errors(client):
    from tests.test_models import register

    sid = session_id(client)
    draft = register(client)
    body = {"analysis_session_id": sid, "kinds": ["prediction"]}
    r = client.post("/simulations", json={**body, "model_version_id": draft["id"]})
    assert r.status_code == 409 and r.json()["detail"]["code"] == "MODEL_IS_DRAFT"
    r = client.post("/simulations", json={**body, "model_version_id": "00000000-0000-0000-0000-000000000000"})
    assert r.status_code == 404
    r = client.post("/simulations", json={"analysis_session_id": sid, "kinds": ["ideal"], "model_version_id": draft["id"]})
    assert r.status_code == 422 and r.json()["detail"]["code"] == "MODEL_WITHOUT_PREDICTION"
