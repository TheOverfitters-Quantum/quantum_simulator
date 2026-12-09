"""SS-03: login, tokens, roles, ownership and user management."""
import subprocess
import sys
from datetime import datetime, timedelta, timezone

import jwt
import pytest

from app import auth, models
from tests.conftest import TEST_PASSWORD, add_user
from tests.test_reports import finished_job  # noqa: F401  (fixture)
from tests.test_simulations import session_id


def bearer(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def token_for(anon, email: str, password: str = TEST_PASSWORD) -> str:
    r = anon.post("/auth/login", json={"email": email, "password": password})
    assert r.status_code == 200, r.text
    return r.json()["access_token"]


# --- login and tokens -------------------------------------------------------------


def test_login_and_me(anon, session_factory):
    user_id = add_user(session_factory, "Ada@Example.org", "user")
    r = anon.post("/auth/login", json={"email": "  ADA@example.org ", "password": TEST_PASSWORD})
    assert r.status_code == 200
    body = r.json()
    assert body["token_type"] == "bearer" and body["expires_in"] == auth.ACCESS_TOKEN_MINUTES * 60
    assert body["user"] == {**body["user"], "id": user_id, "email": "ada@example.org", "role": "user"}
    assert "password_hash" not in body["user"]
    me = anon.get("/auth/me", headers=bearer(body["access_token"])).json()
    assert me["id"] == user_id and me["last_login_at"]


def test_wrong_credentials_are_indistinguishable(anon, session_factory):
    add_user(session_factory, "bob@example.org")
    wrong = anon.post("/auth/login", json={"email": "bob@example.org", "password": "nope-nope-nope"})
    unknown = anon.post("/auth/login", json={"email": "nobody@example.org", "password": "nope-nope-nope"})
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json()


@pytest.mark.parametrize("method,path", [
    ("post", "/circuits/validate"), ("get", "/circuits"), ("get", "/calibration/backends"),
    ("get", "/models"), ("post", "/simulations"), ("get", "/simulations"), ("get", "/auth/me"), ("get", "/users"),
])
def test_endpoints_need_a_token(anon, method, path):
    r = getattr(anon, method)(path, json={}) if method == "post" else anon.get(path)
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"
    assert r.json()["detail"]["code"] == "UNAUTHENTICATED"


def test_health_and_readiness_stay_public(anon):
    assert anon.get("/health").status_code == 200
    assert anon.get("/readiness").status_code in (200, 503)


def test_bad_tokens(anon, session_factory, monkeypatch):
    user_id = add_user(session_factory, "eve@example.org")
    good = token_for(anon, "eve@example.org")
    claims = jwt.decode(good, options={"verify_signature": False})
    forged = jwt.encode(claims, "another-secret-key-0123456789abcdef", algorithm="HS256")
    unsigned = jwt.encode(claims, None, algorithm="none")
    no_version = jwt.encode({k: v for k, v in claims.items() if k != "ver"}, auth.SECRET_KEY, algorithm="HS256")
    for token in (forged, unsigned, no_version, "garbage", good[:-3] + "abc"):
        assert anon.get("/auth/me", headers=bearer(token)).status_code == 401, token
    assert anon.get("/auth/me", headers={"Authorization": f"Basic {good}"}).status_code == 401

    monkeypatch.setattr(auth, "ACCESS_TOKEN_MINUTES", -1)
    expired = token_for(anon, "eve@example.org")
    r = anon.get("/auth/me", headers=bearer(expired))
    assert r.status_code == 401 and r.json()["detail"]["message"] == "Token expired"
    assert user_id


def test_lockout_after_repeated_failures(anon, session_factory):
    add_user(session_factory, "mallory@example.org")
    for _ in range(auth.MAX_FAILED_LOGINS):
        assert anon.post("/auth/login", json={"email": "mallory@example.org", "password": "x" * 12}).status_code == 401
    # locked: even the right password is refused for now
    r = anon.post("/auth/login", json={"email": "mallory@example.org", "password": TEST_PASSWORD})
    assert r.status_code == 423 and r.json()["detail"]["code"] == "ACCOUNT_LOCKED"
    with session_factory() as db:
        user = db.query(models.User).filter_by(email="mallory@example.org").one()
        user.locked_until = datetime.now(timezone.utc) - timedelta(seconds=1)
        db.commit()
    assert anon.post("/auth/login", json={"email": "mallory@example.org", "password": TEST_PASSWORD}).status_code == 200


def test_password_change_revokes_old_tokens(anon, session_factory):
    add_user(session_factory, "carol@example.org")
    old = token_for(anon, "carol@example.org")
    wrong = anon.post("/auth/password", headers=bearer(old),
                      json={"current_password": "not-it-at-all", "new_password": "a new long password"})
    assert wrong.status_code == 403
    weak = anon.post("/auth/password", headers=bearer(old),
                     json={"current_password": TEST_PASSWORD, "new_password": "short"})
    assert weak.status_code == 422 and weak.json()["detail"]["code"] == "WEAK_PASSWORD"
    r = anon.post("/auth/password", headers=bearer(old),
                  json={"current_password": TEST_PASSWORD, "new_password": "a new long password"})
    assert r.status_code == 200
    assert anon.get("/auth/me", headers=bearer(old)).status_code == 401
    assert anon.get("/auth/me", headers=bearer(r.json()["access_token"])).status_code == 200
    assert token_for(anon, "carol@example.org", "a new long password")


def test_signup_is_off_by_default(anon):
    r = anon.post("/auth/signup", json={"email": "new@example.org", "password": "long enough pw"})
    assert r.status_code == 403 and r.json()["detail"]["code"] == "SIGNUP_DISABLED"


def test_signup_when_enabled_gives_the_user_role(anon, monkeypatch):
    from app.routers import auth as auth_router

    monkeypatch.setattr(auth_router, "ALLOW_SIGNUP", True)
    r = anon.post("/auth/signup", json={"email": "new@example.org", "password": "long enough pw", "role": "admin"})
    assert r.status_code == 201 and r.json()["user"]["role"] == "user"
    assert anon.post("/auth/signup", json={"email": "NEW@example.org", "password": "long enough pw"}).status_code == 409


def test_weak_secret_refused_outside_development(monkeypatch):
    monkeypatch.setattr(auth, "API_ENV", "production")
    monkeypatch.setattr(auth, "SECRET_KEY", "change-me")
    with pytest.raises(auth.SettingsError):
        auth.check_settings()
    monkeypatch.setattr(auth, "SECRET_KEY", "x" * 40)
    auth.check_settings()


# --- roles ----------------------------------------------------------------------------


def test_registry_writes_need_model_manager(login):
    from tests.test_models import registration

    user, manager = login("user"), login("model_manager")
    assert user.post("/models", json=registration()).status_code == 403
    mv = manager.post("/models", json=registration()).json()
    assert user.post(f"/models/{mv['id']}/publish").status_code == 403
    assert user.post(f"/models/{mv['id']}/archive").status_code == 403
    assert user.get("/models").status_code == 200 and user.get(f"/models/{mv['id']}").status_code == 200
    assert manager.post(f"/models/{mv['id']}/publish").status_code == 200


def test_admin_can_do_what_a_model_manager_can(login):
    from tests.test_models import registration

    assert login("admin").post("/models", json=registration()).status_code == 201


# --- ownership --------------------------------------------------------------------


def test_jobs_are_private_to_their_owner(login, finished_job, client):  # noqa: F811
    other, admin = login("user"), login("admin")
    for path in ("", "/result", "/report", "/report.pdf"):
        r = other.get(f"/simulations/{finished_job}{path}")
        assert r.status_code == 404 and r.json()["detail"]["code"] == "JOB_NOT_FOUND", path
        assert admin.get(f"/simulations/{finished_job}{path}").status_code == 200, path
    assert client.get(f"/simulations/{finished_job}/report").status_code == 200
    assert other.get("/simulations").json() == []
    assert [j["id"] for j in client.get("/simulations").json()] == [finished_job]
    assert finished_job in [j["id"] for j in admin.get("/simulations").json()]


def test_cannot_start_a_job_on_someone_elses_session(login, client):
    sid = session_id(client)
    r = login("user").post("/simulations", json={"analysis_session_id": sid, "kinds": ["ideal"]})
    assert r.status_code == 404 and r.json()["detail"]["code"] == "SESSION_NOT_FOUND"


def test_circuit_history_is_per_user(login, client):
    session_id(client)
    assert len(client.get("/circuits").json()) == 1
    assert login("user").get("/circuits").json() == []
    assert len(login("admin").get("/circuits").json()) == 1


def test_jobs_record_their_owner(client, session_factory):
    job_id = client.post("/simulations", json={"analysis_session_id": session_id(client), "kinds": ["ideal"]}).json()["id"]
    with session_factory() as db:
        job = db.get(models.SimulationJob, job_id)
        assert job.owner_id == client.user_id == job.analysis_session.owner_id


# --- user management ------------------------------------------------------------


def test_only_admins_manage_users(login):
    for role in ("user", "model_manager"):
        assert login(role).get("/users").status_code == 403
    admin = login("admin")
    r = admin.post("/users", json={"email": "dave@example.org", "password": "long enough pw", "role": "model_manager"})
    assert r.status_code == 201 and r.json()["role"] == "model_manager"
    assert admin.post("/users", json={"email": "Dave@example.org", "password": "long enough pw"}).status_code == 409
    assert admin.post("/users", json={"email": "erin@example.org", "password": "short"}).status_code == 422
    assert admin.post("/users", json={"email": "not-an-email", "password": "long enough pw"}).status_code == 422
    assert admin.post("/users", json={"email": "f@example.org", "password": "long enough pw", "role": "root"}).status_code == 422
    assert "dave@example.org" in [u["email"] for u in admin.get("/users").json()]


def test_deactivation_and_reset_revoke_tokens(login, anon, session_factory):
    admin = login("admin")
    user_id = add_user(session_factory, "frank@example.org")
    token = token_for(anon, "frank@example.org")
    assert admin.patch(f"/users/{user_id}", json={"is_active": False}).json()["is_active"] is False
    assert anon.get("/auth/me", headers=bearer(token)).status_code == 401
    assert anon.post("/auth/login", json={"email": "frank@example.org", "password": TEST_PASSWORD}).status_code == 401

    admin.patch(f"/users/{user_id}", json={"is_active": True})
    token = token_for(anon, "frank@example.org")
    admin.patch(f"/users/{user_id}", json={"password": "a reset password"})
    assert anon.get("/auth/me", headers=bearer(token)).status_code == 401
    assert token_for(anon, "frank@example.org", "a reset password")


def test_role_change_applies_to_existing_tokens(login):
    from tests.test_models import registration

    admin, user = login("admin"), login("user")
    assert user.post("/models", json=registration()).status_code == 403
    admin.patch(f"/users/{user.user_id}", json={"role": "model_manager"})
    assert user.post("/models", json=registration()).status_code == 201


def test_last_admin_cannot_be_removed(login):
    admin = login("admin")
    for change in ({"role": "user"}, {"is_active": False}):
        r = admin.patch(f"/users/{admin.user_id}", json=change)
        assert r.status_code == 409 and r.json()["detail"]["code"] == "LAST_ADMIN"
    second = login("admin")
    assert second.patch(f"/users/{admin.user_id}", json={"role": "user"}).status_code == 200
    assert admin.get("/users").status_code == 403  # demotion is immediate
    assert second.patch("/users/00000000-0000-0000-0000-000000000000", json={"role": "user"}).status_code == 404


def test_manage_create_user(db_url, tmp_path):
    from pathlib import Path

    api_dir = Path(__file__).resolve().parents[1]
    env = {"DATABASE_URL": db_url, "NEW_USER_PASSWORD": "first admin password", "PATH": ""}
    run = lambda *a: subprocess.run([sys.executable, "-m", "app.manage", "create-user", *a],  # noqa: E731
                                    cwd=api_dir, env=env, capture_output=True, text=True)
    r = run("--email", "Root@example.org", "--role", "admin")
    assert r.returncode == 0, r.stderr
    assert "root@example.org (admin)" in r.stdout
    again = run("--email", "root@example.org")
    assert again.returncode != 0 and "already exists" in again.stderr
