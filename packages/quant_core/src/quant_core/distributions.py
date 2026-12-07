"""Seyrek çıktı dağılımı (NFR-07, PR-08, HLD 3.5.5).

Yalnızca sıfırdan büyük olasılıklı bitstring'ler saklanır; 2^n'lik yoğun vektör
yoktur, böylece 20+ qubit'te de aynı format çalışır.

Bit sırası Qiskit ile aynıdır ("little-endian"): bitstring'in en sağdaki karakteri
klasik bit 0'dır. Örn. 2 bitlik "10" → c[1]=1, c[0]=0.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Optional

FORMAT_VERSION = "1"
BIT_ORDER = "little-endian"  # en sağdaki karakter = klasik bit 0
NORMALIZATION_TOLERANCE = 1e-6  # FR-09 kabul kriteri


class DistributionError(ValueError):
    pass


@dataclass(frozen=True)
class Distribution:
    num_bits: int
    probs: Mapping[str, float]
    shots: Optional[int] = None  # None: kesin (örneklenmemiş) dağılım
    meta: Mapping[str, object] = field(default_factory=dict, compare=False)

    def __post_init__(self):
        validate(self.probs, self.num_bits)

    @classmethod
    def from_counts(cls, counts: Mapping[str, int], num_bits: int) -> "Distribution":
        """Qiskit sayımlarından. Çoklu register'daki boşluklar ("01 10") kaldırılır."""
        merged: dict[str, int] = {}
        for key, value in counts.items():
            bits = key.replace(" ", "")
            merged[bits] = merged.get(bits, 0) + int(value)
        shots = sum(merged.values())
        if shots <= 0:
            raise DistributionError("Sayımların toplamı sıfır.")
        probs = {k: v / shots for k, v in merged.items() if v > 0}
        return cls(num_bits=num_bits, probs=probs, shots=shots)

    @classmethod
    def from_probabilities(
        cls, probs: Mapping[str, float], num_bits: int, cutoff: float = 1e-12
    ) -> "Distribution":
        """Kesin olasılıklardan; ``cutoff`` altındaki sayısal artıklar atılır ve
        kalan değerler yeniden normalize edilir."""
        kept = {k: float(v) for k, v in probs.items() if v > cutoff}
        total = sum(kept.values())
        if total <= 0:
            raise DistributionError("Olasılıkların toplamı sıfır.")
        return cls(num_bits=num_bits, probs={k: v / total for k, v in kept.items()})

    def get(self, bitstring: str) -> float:
        return self.probs.get(bitstring, 0.0)

    def to_dict(self) -> dict:
        return {
            "format_version": FORMAT_VERSION,
            "bit_order": BIT_ORDER,
            "num_bits": self.num_bits,
            "shots": self.shots,
            # Sıralı ve yuvarlanmış: aynı dağılım → aynı JSON (checksum kararlılığı).
            "probs": {k: round(v, 12) for k, v in sorted(self.probs.items())},
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> "Distribution":
        if str(data.get("format_version")) != FORMAT_VERSION:
            raise DistributionError(f"Bilinmeyen format sürümü: {data.get('format_version')}")
        shots = data.get("shots")
        return cls(
            num_bits=int(data["num_bits"]),
            probs={k: float(v) for k, v in data["probs"].items()},
            shots=int(shots) if shots is not None else None,
        )


def validate(probs: Mapping[str, float], num_bits: int) -> None:
    """Negatif değer yok, bitstring uzunlukları doğru, toplam 1 ± 1e-6 (FR-09, HLD 3.5.4)."""
    if num_bits < 0:
        raise DistributionError("num_bits negatif olamaz.")
    for key, value in probs.items():
        if len(key) != num_bits or any(ch not in "01" for ch in key):
            raise DistributionError(f"Geçersiz bitstring {key!r} (beklenen {num_bits} bit).")
        if not math.isfinite(value) or value < 0:
            raise DistributionError(f"Geçersiz olasılık {value!r} ({key}).")
    total = sum(probs.values())
    if abs(total - 1.0) > NORMALIZATION_TOLERANCE:
        raise DistributionError(f"Olasılıkların toplamı {total}, 1 olmalı.")
