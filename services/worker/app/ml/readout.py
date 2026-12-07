"""Analitik readout düzeltmesi — ML'in geçmesi gereken fizik-bilgili karşılaştırma.

Qiskit Aer baseline'ı readout hatasını simetrik alır (``readout_error``). Kalibrasyon
ise iki yönü ayrı bildirir: ``prob_meas1_prep0`` (0 hazırlandı, 1 okundu) ve
``prob_meas0_prep1``. Her ölçülen bit için baseline'ın simetrik karışıklık matrisi
geri alınır, asimetrik olan uygulanır:

    T = M_asym · M_sym⁻¹

Sonuç negatif çıkabilir; sıfıra kırpılıp yeniden normalize edilir. 2^n'lik yoğun
vektör kurulduğu için yalnızca ``MAX_DENSE_BITS``'e kadar uygulanır; üstünde
baseline olduğu gibi döner.
"""
from __future__ import annotations

import numpy as np

from quant_core.distributions import Distribution

MAX_DENSE_BITS = 14


def _bit_transforms(measured: list, qubits: dict[int, dict]) -> list[np.ndarray]:
    mats = []
    for q in measured:
        cal = qubits.get(q) if q is not None else None
        if not cal or cal.get("prob_meas1_prep0") is None or cal.get("prob_meas0_prep1") is None:
            mats.append(np.eye(2))
            continue
        e = cal["readout_error"] or 0.0
        p01, p10 = cal["prob_meas1_prep0"], cal["prob_meas0_prep1"]
        # Sütun: gerçek durum, satır: okunan değer.
        m_sym = np.array([[1 - e, e], [e, 1 - e]])
        m_asym = np.array([[1 - p01, p10], [p01, 1 - p10]])
        mats.append(m_asym @ np.linalg.inv(m_sym))
    return mats


def readout_corrected(baseline: Distribution, measured: list, qubits: dict[int, dict]) -> Distribution:
    n = baseline.num_bits
    if n == 0 or n > MAX_DENSE_BITS:
        return baseline
    # Tensör eksenleri: eksen k = klasik bit (n-1-k); bitstring soldan okunur.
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
