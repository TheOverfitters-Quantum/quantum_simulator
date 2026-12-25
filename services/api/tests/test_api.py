from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import create_engine

from app import models
from app.db import Base

BELL = """OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
bit[2] c;
h q[0];
cx q[0], q[1];
c = measure q;
"""


def ghz_qasm(n: int) -> str:
    lines = ["OPENQASM 3.0;", 'include "stdgates.inc";', f"qubit[{n}] q;", f"bit[{n}] c;", "h q[0];"]
    lines += [f"cx q[0], q[{i}];" for i in range(1, n)]
    lines += ["c = measure q;"]
    return "\n".join(lines) + "\n"


def count(session_factory, model) -> int:
    with session_factory() as db:
        return db.query(model).count()


# --- schema -----------------------------------------------------------------


def test_migrations_match_models(db_url):
    """This test breaks if a model changes without a migration."""
    engine = create_engine(db_url)
    with engine.connect() as conn:
        diff = compare_metadata(MigrationContext.configure(conn), Base.metadata)
    engine.dispose()
    assert diff == []


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


# --- /circuits/validate -----------------------------------------------------


def test_validate_bell_default_device(client):
    r = client.post("/circuits/validate", json={"qasm": BELL})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["valid"] is True
    assert body["device_id"] == "fake_kolkata"
    assert body["features"]["two_qubit_gate_count"] == 1
    assert body["features"]["cx_count"] == 1
    assert len(body["transpilation"]["initial_layout"]) == 2
    assert body["simulation_risk"] == "low"
    assert body["calibration_snapshot_id"] and body["analysis_session_id"]
    assert body["errors"] == []


def test_resubmission_reuses_circuit_and_transpilation(client, session_factory):
    """FR-01: same circuit (whitespace only) → same hash, same rows, a new session."""
    reformatted = "\n\n" + "\n".join("  " + line for line in BELL.splitlines()) + "\n\n"
    first = client.post("/circuits/validate", json={"qasm": BELL, "device_id": "fake_manila"}).json()
    second = client.post(
        "/circuits/validate", json={"qasm": reformatted, "device_id": "fake_manila"}
    ).json()
    assert second["circuit_hash"] == first["circuit_hash"]
    assert second["analysis_session_id"] != first["analysis_session_id"]
    assert second["calibration_snapshot_id"] == first["calibration_snapshot_id"]
    assert second["transpilation"] == first["transpilation"]
    assert count(session_factory, models.Circuit) == 1
    assert count(session_factory, models.AnalysisSession) == 2
    assert count(session_factory, models.CircuitTranspilation) == 1
    assert count(session_factory, models.CalibrationSnapshot) == 1


def test_parse_error_is_422_with_line_and_not_persisted(client, session_factory):
    bad = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nh q[0]\nbit[2] c;\n'
    r = client.post("/circuits/validate", json={"qasm": bad})
    assert r.status_code == 422
    err = r.json()["errors"][0]
    assert (err["code"], err["line"], err["field"]) == ("PARSE_ERROR", 5, "qasm")
    assert r.json()["valid"] is False
    assert count(session_factory, models.Circuit) == 0


def test_no_measurement_is_422(client):
    qasm = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[1] q;\nh q[0];\n'
    r = client.post("/circuits/validate", json={"qasm": qasm})
    assert r.status_code == 422
    assert r.json()["errors"][0]["code"] == "NO_MEASUREMENT"


def test_capacity_depends_on_selected_device(client):
    """KD-01: a 6-qubit circuit is rejected on a 5-qubit device and accepted on a 27-qubit one."""
    six = ghz_qasm(6)
    small = client.post("/circuits/validate", json={"qasm": six, "device_id": "fake_manila"})
    assert small.status_code == 422
    assert small.json()["errors"][0]["code"] == "CAPACITY_EXCEEDED"
    big = client.post("/circuits/validate", json={"qasm": six, "device_id": "fake_kolkata"})
    assert big.status_code == 200
    assert big.json()["features"]["num_qubits"] == 6


def test_large_circuit_gets_risk_note_not_rejection(client):
    r = client.post("/circuits/validate", json={"qasm": ghz_qasm(20), "device_id": "fake_kolkata"})
    assert r.status_code == 200
    assert r.json()["simulation_risk"] == "medium"


def test_unknown_device_is_422(client, session_factory):
    r = client.post("/circuits/validate", json={"qasm": BELL, "device_id": "fake_nope"})
    assert r.status_code == 422
    err = r.json()["errors"][0]
    assert (err["code"], err["field"]) == ("UNKNOWN_DEVICE", "device_id")
    assert count(session_factory, models.Circuit) == 0


def test_list_circuits(client):
    client.post("/circuits/validate", json={"qasm": BELL})
    rows = client.get("/circuits", params={"limit": 1000}).json()
    assert len(rows) == 1
    assert rows[0]["features"]["two_qubit_gate_count"] == 1


# --- /calibration -----------------------------------------------------------


def test_backends(client):
    body = client.get("/calibration/backends").json()
    assert body["source"] == "open-source-fake-backend"
    assert {"device_id": "fake_manila", "num_qubits": 5} in body["backends"]


def test_snapshot_append_only(client, session_factory):
    first = client.get("/calibration/snapshot/fake_manila").json()
    second = client.get("/calibration/snapshot/fake_manila").json()
    assert first["created"] is True and second["created"] is False
    assert first["id"] == second["id"]
    assert first["calibrated_at"].startswith("2024")  # the device's calibration date
    assert count(session_factory, models.CalibrationSnapshot) == 1
    assert count(session_factory, models.QubitCalibration) == 5


def test_snapshot_details(client):
    body = client.get("/calibration/snapshot/fake_manila", params={"include_details": True}).json()
    assert [q["qubit"] for q in body["qubits"]] == [0, 1, 2, 3, 4]
    assert any(g["gate"] == "cx" and g["qubits"] == [0, 1] for g in body["gates"])
    assert [0, 1] in body["coupling_map"]
    assert "qubits" not in client.get("/calibration/snapshot/fake_manila").json()


def test_snapshot_unknown_device_404(client):
    r = client.get("/calibration/snapshot/fake_nope")
    assert r.status_code == 404
    assert r.json()["detail"]["code"] == "UNKNOWN_DEVICE"
