"""Analytic readout correction — the physics-informed comparison ML has to beat.

The Qiskit Aer baseline treats readout error as symmetric (``readout_error``). The
calibration reports the two directions separately: ``prob_meas1_prep0`` (prepared 0,
read 1) and ``prob_meas0_prep1``. For each measured bit the baseline's symmetric
confusion matrix is undone and the asymmetric one applied:

    T = M_asym · M_sym⁻¹

The result can go negative; it is clipped at zero and renormalised. A dense 2^n
vector is built, so it is applied only up to ``MAX_DENSE_BITS``; above that the
baseline is returned unchanged.

A qubit whose symmetric error is (close to) 0.5 reads out noise: ``M_sym`` is
singular or nearly so, the baseline carries no information about that bit, and
undoing it would only amplify shot noise. Such bits (dead qubits in some fake
backends, e.g. 27 on fake_cusco) are left as the baseline has them.
"""
from __future__ import annotations

import numpy as np

from quant_core.distributions import Distribution

MAX_DENSE_BITS = 14
MIN_READOUT_CONTRAST = 0.02  # |1 - 2e| below this: the bit is noise, leave it alone


def _bit_transforms(measured: list, qubits: dict[int, dict]) -> list[np.ndarray]:
    mats = []
    for q in measured:
        cal = qubits.get(q) if q is not None else None
        if not cal or cal.get("prob_meas1_prep0") is None or cal.get("prob_meas0_prep1") is None:
            mats.append(np.eye(2))
            continue
        e = cal["readout_error"] or 0.0
        if abs(1 - 2 * e) < MIN_READOUT_CONTRAST:
            mats.append(np.eye(2))
            continue
        p01, p10 = cal["prob_meas1_prep0"], cal["prob_meas0_prep1"]
        # Column: true state, row: value read.
        m_sym = np.array([[1 - e, e], [e, 1 - e]])
        m_asym = np.array([[1 - p01, p10], [p01, 1 - p10]])
        mats.append(m_asym @ np.linalg.inv(m_sym))
    return mats


def readout_corrected(baseline: Distribution, measured: list, qubits: dict[int, dict]) -> Distribution:
    n = baseline.num_bits
    if n == 0 or n > MAX_DENSE_BITS:
        return baseline
    # Tensor axes: axis k = classical bit (n-1-k); the bitstring is read from the left.
    vec = np.zeros(2**n)
    for key, p in baseline.probs.items():
        vec[int(key, 2)] = p
    tensor = vec.reshape([2] * n)
    for clbit, mat in enumerate(_bit_transforms(measured, qubits)):
        axis = n - 1 - clbit
        tensor = np.moveaxis(np.tensordot(mat, tensor, axes=([1], [axis])), 0, axis)
    out = np.clip(tensor.reshape(-1), 0, None)
    probs = {format(i, f"0{n}b"): float(p) for i, p in enumerate(out) if p > 1e-12}
    return Distribution.from_probabilities(probs, n)
