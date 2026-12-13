"""SS-10 worker side: claim, lease/heartbeat, retries, reaper, results in the object store.

The database is built by the API's own migrations and the analysis session by the
API's own /circuits/validate (in a subprocess, since both services are called ``app``),
so these tests also check the contract between the two services.
"""
import json
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import fakeredis
import pytest
from sqlalchemy import create_engine, insert, update

from app.jobs.queue import JobQueue
from app.jobs.runner import Worker
from app.jobs.simulate import simulate
from app.jobs.store import JobStore, utcnow
from quant_core.circuits import CircuitError
from quant_core.storage import LocalObjectStore, get_json

API_DIR = Path(__file__).resolve().parents[2] / "api"
BELL = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nbit[2] c;\nh q[0];\ncx q[0], q[1];\nc = measure q;\n'

MAKE_SESSION = r"""
import json, sys
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from app.db import get_db
from app.jobs import get_queue
from app.main import app

url, qasm, device = sys.argv[1:4]
cfg = Config("alembic.ini"); cfg.set_main_option("script_location", "alembic")
cfg.cmd_opts = type("Opts", (), {"x": [f"url={url}"]})()
command.upgrade(cfg, "head")
Session = sessionmaker(bind=create_engine(url))
def _db():
    db = Session()
    try:
        yield db
    finally:
        db.close()
app.dependency_overrides[get_db] = _db
from app.auth import current_user
from app.models import User
with Session() as db:
    user = User(email="worker-tests@example.org", password_hash="x", role="user",
                is_active=True, token_version=0, failed_logins=0)
    db.add(user); db.commit(); db.refresh(user); db.expunge(user)
app.dependency_overrides[current_user] = lambda: user
from app.limits import RateLimiter, get_limiter
import fakeredis
app.dependency_overrides[get_limiter] = lambda: RateLimiter(fakeredis.FakeRedis())
r = TestClient(app).post("/circuits/validate", json={"qasm": qasm, "device_id": device})
print(json.dumps(r.json()))
"""


@pytest.fixture(scope="module")
def session_db(tmp_path_factory):
    url = f"sqlite:///{tmp_path_factory.mktemp('db') / 'jobs.db'}"
    out = subprocess.run([sys.executable, "-W", "ignore", "-c", MAKE_SESSION, url, BELL, "fake_manila"],
                         cwd=API_DIR, capture_output=True, text=True, check=True)
    body = json.loads(out.stdout.strip().splitlines()[-1])
    assert body["valid"], body
    return url, body["analysis_session_id"], body["transpilation"]["initial_layout"]


@pytest.fixture()
def env(session_db, tmp_path):
    url, sid, layout = session_db
    jobs = JobStore(create_engine(url))
    queue = JobQueue(fakeredis.FakeRedis(decode_responses=True))
    store = LocalObjectStore(tmp_path / "objects")
    return jobs, queue, store, sid, layout


def new_job(jobs: JobStore, sid: str, kinds=("ideal", "baseline"), shots=2000, seed=7, **extra) -> str:
    import uuid

    job_id = str(uuid.uuid4())
    with jobs.engine.begin() as conn:
        conn.execute(insert(jobs.jobs).values(
            id=job_id, analysis_session_id=sid, kinds=list(kinds), shots=shots, seed=seed, status="queued",
            **{"attempts": 0, "max_attempts": 3, "created_at": utcnow(), "enqueued_at": utcnow(), **extra}))
    return job_id


def worker(env, compute=simulate, **kw) -> Worker:
    jobs, queue, store, *_ = env
    return Worker(jobs, queue, store, worker_id=kw.pop("worker_id", "w1"), reap_every=1e9, compute=compute, **kw)


def test_job_runs_end_to_end(env):
    jobs, queue, store, sid, layout = env
    job_id = new_job(jobs, sid)
    queue.push(job_id)
    assert worker(env).run_once(timeout=1) == job_id

    row = jobs.status(job_id)
    assert row["status"] == "succeeded" and row["attempts"] == 1 and row["lease_expires_at"] is None
    assert set(row["results"]) == {"ideal", "baseline"}
    ideal = get_json(store, row["results"]["ideal"]["key"], row["results"]["ideal"]["sha256"])
    baseline = get_json(store, row["results"]["baseline"]["key"], row["results"]["baseline"]["sha256"])
    assert ideal["probs"] == {"00": 0.5, "11": 0.5} and ideal["shots"] is None
    assert baseline["shots"] == 2000 and abs(sum(baseline["probs"].values()) - 1) < 1e-9
    m = row["metrics"]["baseline_vs_ideal"]
    assert 0 < m["tvd"] < 0.2 and set(m) == {"tvd", "jsd", "mae", "weighted_jaccard"}
    assert row["info"]["layout_matches_session"] is True and row["info"]["initial_layout"] == layout

    # same session, shots and seed → byte-identical result (NFR-10)
    again = new_job(jobs, sid)
    queue.push(again)
    worker(env).run_once(timeout=1)
    assert jobs.status(again)["results"]["baseline"]["sha256"] == row["results"]["baseline"]["sha256"]


def test_duplicate_delivery_runs_once(env):
    jobs, queue, _, sid, _ = env
    calls = []

    def compute(*a):
        calls.append(a)
        return simulate(*a)

    job_id = new_job(jobs, sid, kinds=("ideal",))
    queue.push(job_id)
    queue.push(job_id)
    w = worker(env, compute)
    assert w.run_once(timeout=1) == job_id
    assert w.run_once(timeout=1) is None
    assert len(calls) == 1 and jobs.status(job_id)["attempts"] == 1


def test_input_errors_fail_at_once(env):
    jobs, queue, _, sid, _ = env

    def bad(*a):
        raise CircuitError("CAPACITY_EXCEEDED", "too big")

    job_id = new_job(jobs, sid)
    queue.push(job_id)
    worker(env, bad).run_once(timeout=1)
    row = jobs.status(job_id)
    assert (row["status"], row["error_code"], row["attempts"]) == ("failed", "CAPACITY_EXCEEDED", 1)
    assert queue.client.llen(queue.name) == 0


def test_transient_errors_are_retried_then_fail(env):
    jobs, queue, _, sid, _ = env
    flaky_calls = []

    def flaky(*a):
        flaky_calls.append(1)
        if len(flaky_calls) == 1:
            raise RuntimeError("simulator crashed")
        return simulate(*a)

    job_id = new_job(jobs, sid, kinds=("ideal",))
    queue.push(job_id)
    w = worker(env, flaky)
    w.run_once(timeout=1)
    row = jobs.status(job_id)
    assert row["status"] == "queued" and row["error_code"] == "WORKER_ERROR" and row["attempts"] == 1
    w.run_once(timeout=1)
    row = jobs.status(job_id)
    assert row["status"] == "succeeded" and row["attempts"] == 2 and row["error_code"] is None

    def broken(*a):
        raise RuntimeError("always")

    job_id = new_job(jobs, sid)
    queue.push(job_id)
    w = worker(env, broken)
    for _ in range(4):
        w.run_once(timeout=0.2)
    row = jobs.status(job_id)
    assert (row["status"], row["error_code"], row["attempts"]) == ("failed", "WORKER_ERROR", 3)


def test_reaper_recovers_dead_workers_and_lost_pushes(env):
    jobs, queue, _, sid, _ = env
    # a worker claimed the job, then died: its lease runs out
    job_id = new_job(jobs, sid, kinds=("ideal",))
    assert jobs.claim(job_id, "dead", timedelta(seconds=-1))
    # the API committed this one but its push to Redis failed
    lost = new_job(jobs, sid, kinds=("ideal",), enqueued_at=None)
    # this one used up its attempts
    spent = new_job(jobs, sid, kinds=("ideal",))
    with jobs.engine.begin() as conn:
        conn.execute(update(jobs.jobs).where(jobs.jobs.c.id == spent).values(attempts=2))
    assert jobs.claim(spent, "dead", timedelta(seconds=-1))

    w = worker(env)
    w.reap()
    assert sorted(queue.client.lrange(queue.name, 0, -1)) == sorted([job_id, lost])
    assert jobs.status(spent)["status"] == "failed" and jobs.status(spent)["error_code"] == "LEASE_EXPIRED"
    assert w.run_once(timeout=1) and w.run_once(timeout=1)
    assert jobs.status(job_id)["status"] == "succeeded" and jobs.status(job_id)["attempts"] == 2
    assert jobs.status(lost)["status"] == "succeeded"
    # the dead worker comes back: it may not overwrite or renew anything
    assert not jobs.heartbeat(job_id, "dead", timedelta(seconds=60))
    assert not jobs.succeed(job_id, "dead", {}, {}, {})


def test_heartbeat_keeps_a_long_job_alive(env):
    jobs, queue, _, sid, _ = env
    seen = []

    def slow(*a):
        import time

        time.sleep(0.6)
        seen.append(jobs.status(job_id)["lease_expires_at"])
        return simulate(*a)

    job_id = new_job(jobs, sid, kinds=("ideal",))
    queue.push(job_id)
    started = utcnow()
    worker(env, slow, lease=timedelta(seconds=0.3), heartbeat_every=0.1).run_once(timeout=1)
    # mid-job, the lease (0.3 s) had been renewed beyond start + one lease
    first_deadline = (started + timedelta(seconds=0.3)).replace(tzinfo=None)
    assert seen[0].replace(tzinfo=None) > first_deadline
    assert jobs.status(job_id)["status"] == "succeeded"


def test_idle_poll_timeouts_are_not_errors():
    from redis.exceptions import TimeoutError as RedisTimeout

    class Slow:
        def brpop(self, *a, **k):
            raise RedisTimeout("Timeout reading from socket")

    assert JobQueue(Slow()).pop(timeout=0.1) is None



# --- prediction jobs (FR-09/10) ------------------------------------------------


_versions = iter(range(1, 1000))


def register_model(jobs: JobStore, bundle, sha=None, uri=None) -> str:
    import uuid

    from app.ml import registry as R

    meta = R.read_metadata(bundle)
    mv_id = str(uuid.uuid4())
    with jobs.engine.begin() as conn:
        conn.execute(insert(jobs.model_versions).values(
            id=mv_id, name="twin_gbm", version=next(_versions), bundle_id=f"{meta['bundle_id']}-{mv_id[:8]}",
            status="archived", artifact_uri=uri or bundle.resolve().as_uri(),
            artifact_sha256=sha or meta["files"]["model.pkl"]["sha256"],
            configuration={}, training={}, metrics={}, versions={}, code={}, created_at=utcnow()))
    return mv_id


def test_prediction_job(env, bundle):
    from app.ml import registry as R

    jobs, queue, store, sid, _ = env
    # the bundle is read from the object store, as on a separate worker machine
    uri = R.upload_bundle(bundle, store)
    mv_id = register_model(jobs, bundle, uri=uri)
    w = worker(env)
    loads = []
    original = w.models.get
    w.models.get = lambda v: (loads.append(v), original(v))[1]

    ids = []
    for kinds in (("baseline", "ideal", "prediction"), ("prediction",)):
        job_id = new_job(jobs, sid, kinds=kinds, model_version_id=mv_id)
        queue.push(job_id)
        assert w.run_once(timeout=1) == job_id
        ids.append(job_id)
    row = jobs.status(ids[0])
    assert row["status"] == "succeeded", row["error_message"]
    assert set(row["results"]) == {"ideal", "baseline", "prediction"}
    pred = get_json(store, row["results"]["prediction"]["key"], row["results"]["prediction"]["sha256"])
    assert abs(sum(pred["probs"].values()) - 1) < 1e-6
    m = row["metrics"]
    assert 0 < m["prediction"]["expected_error_tvd"] <= m["prediction"]["upper_bound_tvd"]
    assert 0 <= m["prediction"]["reliability"] <= 1 and m["prediction"]["model_shots"] == 1024
    dom = m["prediction"]["domain"]  # the guard ran against the bundle's training domain (KD-16)
    assert dom["device"] in ("seen", "unseen", "larger", "new_gate") and dom["correction"] in ("twin", "twin_gbm")
    assert {"prediction_vs_baseline", "prediction_vs_ideal", "baseline_vs_ideal"} <= set(m)
    assert row["info"]["model"]["id"] == mv_id
    assert jobs.status(ids[1])["status"] == "succeeded"
    assert len(w.models._cache) == 1 and len(loads) == 2  # loaded once, served twice


def test_prediction_with_a_bad_bundle_fails_at_once(env, bundle):
    jobs, queue, _, sid, _ = env
    mv_id = register_model(jobs, bundle, sha="0" * 64)
    job_id = new_job(jobs, sid, kinds=("prediction",), model_version_id=mv_id)
    queue.push(job_id)
    worker(env).run_once(timeout=1)
    row = jobs.status(job_id)
    assert (row["status"], row["error_code"], row["attempts"]) == ("failed", "MODEL_BUNDLE_INVALID", 1)


def test_prediction_uses_the_active_adaptation(env, bundle):
    """KD-17: the device's active adaptation is read at every prediction."""
    import uuid

    jobs, queue, store, sid, _ = env
    mv_id = register_model(jobs, bundle)
    w = worker(env)

    def predict():
        job_id = new_job(jobs, sid, kinds=("prediction",), model_version_id=mv_id)
        queue.push(job_id)
        assert w.run_once(timeout=1) == job_id
        row = jobs.status(job_id)
        assert row["status"] == "succeeded", row["error_message"]
        pred = get_json(store, row["results"]["prediction"]["key"], row["results"]["prediction"]["sha256"])
        return row["metrics"]["prediction"], pred["probs"]

    plain, plain_probs = predict()
    assert plain["adaptation"] is None and plain["domain"]["adapted"] is False

    ad_id = str(uuid.uuid4())
    with jobs.engine.begin() as conn:
        conn.execute(insert(jobs.adaptations).values(
            id=ad_id, model_version_id=mv_id, device_id="fake_manila", shift_theta=0.8, shift_phi=-1.5,
            accepted=True, active=True, evidence={}, measurements_sha256="0" * 64, created_at=utcnow()))
    adapted, adapted_probs = predict()
    assert adapted["adaptation"] == {"id": ad_id, "shift": [0.8, -1.5]}
    assert adapted["domain"]["adapted"] is True and adapted["domain"]["correction"] == "twin"
    assert adapted_probs != plain_probs

    with jobs.engine.begin() as conn:
        conn.execute(update(jobs.adaptations).where(jobs.adaptations.c.id == ad_id).values(active=False))
    again, again_probs = predict()
    assert again["adaptation"] is None and again["domain"]["adapted"] is False
    assert again_probs == plain_probs
    assert len(w.models._cache) == 1  # no reload was needed
