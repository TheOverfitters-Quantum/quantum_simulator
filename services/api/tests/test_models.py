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
