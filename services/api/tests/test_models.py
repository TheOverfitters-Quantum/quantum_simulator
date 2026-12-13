"""FR-15 model registry and publishing flow."""
import itertools

import pytest
from sqlalchemy.exc import IntegrityError

from app import models

_ids = itertools.count(1)
DATA_A = {"runs.jsonl.gz": "a" * 64}
DATA_B = {"runs.jsonl.gz": "b" * 64}


def registration(cv_tvd=0.04, dataset=DATA_A, name="twin_gbm"):
    n = next(_ids)
    body = {
        "name": name,
        "bundle_id": f"{name}-test-{n}",
        "artifact_uri": f"file:///models/{name}-test-{n}",
        "artifact_sha256": f"{n:064x}",
        "configuration": {"kind": name},
        "training": {"dataset_files": dataset},
        "metrics": {} if cv_tvd is None else {"cv_tvd": cv_tvd},
        "versions": {"qiskit": "2.6.3"},
        "code": {"git_commit": None},
    }
    return body


def register(client, **kw) -> dict:
    r = client.post("/models", json=registration(**kw))
    assert r.status_code == 201, r.text
    return r.json()


def test_register_assigns_increasing_versions_per_name(client):
    a = register(client)
    b = register(client)
    other = register(client, name="gbm")
    assert (a["version"], b["version"], other["version"]) == (1, 2, 1)
    assert a["status"] == "draft" and a["published_at"] is None
    assert [m["version"] for m in client.get("/models", params={"name": "twin_gbm"}).json()] == [2, 1]


def test_register_rejects_duplicates_and_bad_hashes(client):
    body = registration()
    assert client.post("/models", json=body).status_code == 201
    r = client.post("/models", json=body)
    assert r.status_code == 409 and r.json()["detail"]["code"] == "BUNDLE_ALREADY_REGISTERED"
    bad = registration()
    bad["artifact_sha256"] = "not-a-hash"
    assert client.post("/models", json=bad).status_code == 422


def test_publish_archive_and_rollback(client):
    assert client.get("/models/published/twin_gbm").status_code == 404
    v1 = register(client, cv_tvd=0.040)
    v2 = register(client, cv_tvd=0.038)

    r = client.post(f"/models/{v1['id']}/publish")
    assert r.status_code == 200 and r.json()["gate"]["code"] == "FIRST_PUBLISHED"
    r = client.post(f"/models/{v2['id']}/publish", json={"notes": "better on the same data"})
    body = r.json()
    assert r.status_code == 200 and body["gate"]["code"] == "NOT_WORSE"
    assert body["archived"]["id"] == v1["id"] and body["archived"]["status"] == "archived"
    assert client.get("/models/published/twin_gbm").json()["id"] == v2["id"]

    # rollback: v1 is worse on the same data, so it needs force
    r = client.post(f"/models/{v1['id']}/publish")
    assert r.status_code == 409 and r.json()["detail"]["code"] == "WORSE_THAN_PUBLISHED"
    r = client.post(f"/models/{v1['id']}/publish", json={"force": True})
    assert r.status_code == 200 and r.json()["gate"]["forced"] is True
    assert client.get("/models/published/twin_gbm").json()["id"] == v1["id"]
    assert client.get(f"/models/{v2['id']}").json()["status"] == "archived"
    assert len(client.get("/models", params={"status": "published"}).json()) == 1


def test_quality_gate(client):
    unevaluated = register(client, cv_tvd=None)
    r = client.post(f"/models/{unevaluated['id']}/publish")
    assert r.status_code == 409 and r.json()["detail"]["code"] == "NOT_EVALUATED"

    first = register(client, cv_tvd=0.04)
    assert client.post(f"/models/{first['id']}/publish").status_code == 200
    # worse number, but on another dataset: not comparable, allowed
    other_data = register(client, cv_tvd=0.06, dataset=DATA_B)
    r = client.post(f"/models/{other_data['id']}/publish")
    assert r.status_code == 200 and r.json()["gate"]["code"] == "NOT_COMPARABLE"
    again = client.post(f"/models/{other_data['id']}/publish")
    assert again.status_code == 409 and again.json()["detail"]["code"] == "ALREADY_PUBLISHED"


def test_archive_and_errors(client):
    v = register(client)
    r = client.post(f"/models/{v['id']}/archive")
    assert r.status_code == 200 and r.json()["status"] == "archived" and r.json()["archived_at"]
    assert client.post(f"/models/{v['id']}/archive").status_code == 409
    assert client.get("/models/00000000-0000-0000-0000-000000000000").status_code == 404
    assert client.get("/models", params={"status": "nope"}).status_code == 422


def test_database_allows_one_published_version_per_name(session_factory):
    """The partial unique index backs the rule even if application code is bypassed."""
    with session_factory() as db:
        for n in (1, 2):
            db.add(models.ModelVersion(
                name="twin_gbm", version=n, bundle_id=f"b{n}", status="published",
                artifact_uri="file:///x", artifact_sha256="0" * 64, configuration={}, training={},
                metrics={}, versions={}, code={},
            ))
        with pytest.raises(IntegrityError):
            db.commit()


# --- device adaptations (KD-17) --------------------------------------------------


def adaptation(mv, device="fake_fez", accepted=True, shift=(-0.2, -2.0)):
    return {"bundle_id": mv["bundle_id"], "device_id": device, "shift": list(shift), "accepted": accepted,
            "evidence": {"check_tvd": {"before": 0.05, "after": 0.04}, "runs": 16},
            "measurements_sha256": "c" * 64}


def test_adaptation_lifecycle(client):
    mv = register(client)
    url = f"/models/{mv['id']}/adaptations"
    first = client.post(url, json=adaptation(mv))
    assert first.status_code == 201, first.text
    a1 = first.json()
    assert a1["active"] and a1["accepted"] and (a1["shift_theta"], a1["shift_phi"]) == (-0.2, -2.0)

    # a rejected one is kept as a record but does not replace the active one
    rejected = client.post(url, json=adaptation(mv, accepted=False, shift=(0.5, 0.5))).json()
    assert not rejected["active"]
    assert [a["id"] for a in client.get(url, params={"active": True}).json()] == [a1["id"]]

    # a new accepted one takes over; the previous one is deactivated
    a2 = client.post(url, json=adaptation(mv, shift=(-0.1, -1.0))).json()
    rows = {a["id"]: a for a in client.get(url, params={"device_id": "fake_fez"}).json()}
    assert rows[a2["id"]]["active"] and not rows[a1["id"]]["active"] and rows[a1["id"]]["deactivated_at"]
    assert len(rows) == 3

    # other devices are independent
    other = client.post(url, json=adaptation(mv, device="fake_torino")).json()
    assert other["active"] and client.get(url, params={"active": True}).json().__len__() == 2

    r = client.post(f"{url}/{a2['id']}/deactivate")
    assert r.status_code == 200 and not r.json()["active"]
    assert client.post(f"{url}/{a2['id']}/deactivate").json()["detail"]["code"] == "NOT_ACTIVE"
    assert client.post(f"{url}/{a1['id']}x/deactivate").status_code == 404


def test_adaptation_is_checked(client, login):
    mv = register(client)
    url = f"/models/{mv['id']}/adaptations"
    wrong = adaptation(mv)
    wrong["bundle_id"] = "another-bundle"
    assert client.post(url, json=wrong).json()["detail"]["code"] == "BUNDLE_MISMATCH"
    assert client.post(url, json=adaptation(mv, device="fake_nowhere")).json()["detail"]["code"] == "UNKNOWN_DEVICE"
    bad = adaptation(mv)
    bad["shift"] = [0.1]
    assert client.post(url, json=bad).status_code == 422
    assert client.post("/models/00000000-0000-0000-0000-000000000000/adaptations",
                       json=adaptation(mv)).status_code == 404
    user = login("user")
    assert user.post(url, json=adaptation(mv)).status_code == 403
    assert user.get(url).status_code == 200  # reading needs only a signed-in user
    assert [m["id"] for m in client.get("/models", params={"bundle_id": mv["bundle_id"]}).json()] == [mv["id"]]


def test_database_allows_one_active_adaptation_per_device(client, session_factory):
    mv = register(client)
    with session_factory() as db:
        for _ in range(2):
            db.add(models.DeviceAdaptation(model_version_id=mv["id"], device_id="fake_fez", shift_theta=0, shift_phi=0,
                                           accepted=True, active=True, evidence={}, measurements_sha256="0" * 64))
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()
        db.add(models.DeviceAdaptation(model_version_id=mv["id"], device_id="fake_fez", shift_theta=0, shift_phi=0,
                                       accepted=False, active=True, evidence={}, measurements_sha256="0" * 64))
        with pytest.raises(IntegrityError):  # only an accepted adaptation can be active
            db.commit()
