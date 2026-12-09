"""KD-14: job quotas (database) and rate limits (Redis)."""
from datetime import timedelta

import pytest

from app import limits, models
from app.jobs import now
from app.main import app
from tests.conftest import TEST_PASSWORD, add_user
from tests.test_api import BELL
from tests.test_comparisons import model, start  # noqa: F401  (fixture)
from tests.test_simulations import session_id


def new_job(client, sid=None):
    return client.post("/simulations", json={"analysis_session_id": sid or session_id(client), "kinds": ["ideal"]})


def set_jobs(session_factory, user_id, **values):
    with session_factory() as db:
        for job in db.query(models.SimulationJob).filter_by(owner_id=user_id):
            for k, v in values.items():
                setattr(job, k, v(job) if callable(v) else v)
        db.commit()


# --- job quotas ----------------------------------------------------------------------


def test_active_jobs_quota(client, session_factory, monkeypatch):
    monkeypatch.setattr(limits, "MAX_ACTIVE_JOBS", 2)
    sid = session_id(client)
    assert new_job(client, sid).status_code == 202 and new_job(client, sid).status_code == 202
    r = new_job(client, sid)
    assert r.status_code == 429
    assert r.json()["detail"] == {**r.json()["detail"], "code": "QUOTA_ACTIVE_JOBS", "limit": 2, "used": 2, "requested": 1}
    assert int(r.headers["retry-after"]) > 0
    set_jobs(session_factory, client.user_id, status="succeeded")  # finished jobs free the slots
    assert new_job(client, sid).status_code == 202


def test_a_comparison_counts_one_job_per_device(client, model, session_factory, monkeypatch):  # noqa: F811
    monkeypatch.setattr(limits, "MAX_ACTIVE_JOBS", 2)
    r = start(client)  # three devices
    assert r.status_code == 429 and r.json()["detail"]["requested"] == 3
    with session_factory() as db:  # rejected before any work was done
        assert db.query(models.AnalysisSession).count() == 0 and db.query(models.Comparison).count() == 0
    assert start(client, ["fake_manila", "fake_lima"]).status_code == 202


def test_daily_quota(client, session_factory, monkeypatch):
    monkeypatch.setattr(limits, "MAX_JOBS_PER_DAY", 3)
    sid = session_id(client)
    for _ in range(3):
        assert new_job(client, sid).status_code == 202
    set_jobs(session_factory, client.user_id, status="succeeded")
    r = new_job(client, sid)
    assert r.status_code == 429 and r.json()["detail"]["code"] == "QUOTA_DAILY_JOBS"
    assert 86000 < int(r.headers["retry-after"]) <= 86400
    # a day later the window has moved on
    set_jobs(session_factory, client.user_id, created_at=lambda j: j.created_at - timedelta(hours=25))
    assert new_job(client, sid).status_code == 202


def test_quota_endpoint_and_admin_exemption(client, login, monkeypatch):
    monkeypatch.setattr(limits, "MAX_ACTIVE_JOBS", 1)
    new_job(client)
    q = client.get("/auth/quota").json()
    assert q == {"exempt": False, "active_jobs": {"used": 1, "limit": 1}, "jobs_last_24h": {"used": 1, "limit": 300}}
    admin = login("admin")
    sid = session_id(admin)
    assert new_job(admin, sid).status_code == 202 and new_job(admin, sid).status_code == 202
    assert admin.get("/auth/quota").json()["active_jobs"] == {"used": 2, "limit": None}


def test_zero_turns_a_quota_off(client, monkeypatch):
    monkeypatch.setattr(limits, "MAX_ACTIVE_JOBS", 0)
    sid = session_id(client)
    assert all(new_job(client, sid).status_code == 202 for _ in range(3))
    assert client.get("/auth/quota").json()["active_jobs"]["limit"] is None


# --- rate limits ------------------------------------------------------------------


def test_work_endpoints_are_rate_limited_per_user(client, login, monkeypatch):
    monkeypatch.setattr(limits, "WORK_REQUESTS_PER_MINUTE", 3)
    for _ in range(3):
        assert client.post("/circuits/validate", json={"qasm": BELL}).status_code == 200
    r = client.post("/circuits/validate", json={"qasm": BELL})
    assert r.status_code == 429 and r.json()["detail"]["code"] == "RATE_LIMITED"
    assert 0 < int(r.headers["retry-after"]) <= 60
    assert client.get("/circuits").status_code == 200  # reading is not limited
    assert login("user").post("/circuits/validate", json={"qasm": BELL}).status_code == 200  # per user
    admin = login("admin")
    assert all(admin.post("/circuits/validate", json={"qasm": BELL}).status_code == 200 for _ in range(4))


def test_login_is_rate_limited_per_address(anon, session_factory, monkeypatch):
    monkeypatch.setattr(limits, "LOGINS_PER_ADDRESS", 3)
    add_user(session_factory, "zed@example.org")
    body = {"email": "zed@example.org", "password": TEST_PASSWORD}
    for _ in range(3):
        assert anon.post("/auth/login", json=body).status_code == 200
    r = anon.post("/auth/login", json=body)
    assert r.status_code == 429 and "retry-after" in r.headers


def test_limits_are_skipped_when_redis_is_down(client, monkeypatch):
    class Down:
        def pipeline(self):
            raise ConnectionError("redis is down")

    monkeypatch.setattr(limits, "WORK_REQUESTS_PER_MINUTE", 1)
    app.dependency_overrides[limits.get_limiter] = lambda: limits.RateLimiter(Down())
    assert all(client.post("/circuits/validate", json={"qasm": BELL}).status_code == 200 for _ in range(3))
