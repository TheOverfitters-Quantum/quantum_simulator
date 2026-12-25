from datetime import datetime

import pytest

from quant_core import calibration as K


def test_list_devices_sorted_and_includes_known():
    devices = K.list_devices()
    ids = [d["device_id"] for d in devices]
    assert "fake_manila" in ids and "fake_kolkata" in ids
    sizes = [d["num_qubits"] for d in devices]
    assert sizes == sorted(sizes)


def test_unknown_device():
    with pytest.raises(K.UnknownDeviceError):
        K.get_backend("fake_does_not_exist")


def test_snapshot_is_per_qubit():
    snap = K.get_snapshot("fake_manila")
    assert snap.source == K.SOURCE_FAKE_BACKEND
    assert snap.num_qubits == 5
    assert [q.qubit for q in snap.qubits] == list(range(5))
    q0 = snap.qubits[0]
    # Real calibration values are in a sensible range with the right units (µs, probability).
    assert 1 < q0.t1_us < 10_000
    assert 0 <= q0.readout_error <= 1
    assert q0.prob_meas0_prep1 is not None and q0.prob_meas1_prep0 is not None


def test_snapshot_calibrated_at_is_backend_date_not_now():
    snap = K.get_snapshot("fake_manila")
    assert isinstance(snap.calibrated_at, datetime)
    assert snap.calibrated_at.tzinfo is not None
    assert snap.calibrated_at.year < datetime.now().year  # retired device: a past date


def test_snapshot_gates_and_coupling():
    snap = K.get_snapshot("fake_manila")
    two_q = [g for g in snap.gates if len(g.qubits) == 2]
    assert two_q, "there must be a two-qubit gate calibration"
    assert all(g.error is not None and g.duration_ns > 0 for g in two_q)
    assert (0, 1) in snap.coupling_map
    assert "measure" not in snap.basis_gates
    assert not {"if_else", "for_loop"} & set(snap.basis_gates)


def test_summary_excludes_virtual_gates():
    snap = K.get_snapshot("fake_manila")
    s = snap.summary()
    # rz error is 0; had it entered the average, the single-qubit error would come out too low.
    sx_errors = [g.error for g in snap.gates if g.gate == "sx"]
    assert s["avg_single_qubit_error"] == pytest.approx(sum(sx_errors) / len(sx_errors))
    assert s["max_two_qubit_error"] >= s["avg_two_qubit_error"]


def test_checksum_stable_and_device_specific():
    a = K.get_snapshot("fake_manila").checksum
    K.get_snapshot.cache_clear()
    assert K.get_snapshot("fake_manila").checksum == a
    assert K.get_snapshot("fake_lima").checksum != a


def test_large_device_supported():
    """NFR-07: the schema is not hard-wired to 5 qubits."""
    snap = K.get_snapshot("fake_kingston")
    assert snap.num_qubits == 156
    assert len(snap.qubits) == 156
