"""SS-09 comparison metrics (FR-11).

All metrics work on sparse distributions, over the union of the two distributions'
supports (no dense 2^n vector is built).

| Metric | Range | Identical distributions | Disjoint distributions |
|---|---|---|---|
| TVD | [0, 1] | 0 | 1 |
| JSD (log2) | [0, 1] | 0 | 1 |
| Weighted Jaccard | [0, 1] | 1 | 0 |
| MAE | [0, 1] | 0 | — |

MAE is averaged over the bitstrings in the support union, so it shrinks as the support
grows. TVD/JSD are the primary comparison metrics; MAE is supplementary.
"""
from __future__ import annotations

import math

from quant_core.distributions import Distribution


def _support(p: Distribution, q: Distribution) -> list[str]:
    if p.num_bits != q.num_bits:
        raise ValueError(f"Bit sayıları farklı: {p.num_bits} ve {q.num_bits}.")
    return sorted(set(p.probs) | set(q.probs))


def tvd(p: Distribution, q: Distribution) -> float:
    """Total Variation Distance: ½ Σ |p − q|."""
    return 0.5 * sum(abs(p.get(k) - q.get(k)) for k in _support(p, q))


def jsd(p: Distribution, q: Distribution) -> float:
    """Jensen-Shannon divergence, log base 2 (result in [0, 1])."""

    def _kl_to_mid(a: float, m: float) -> float:
        return a * math.log2(a / m) if a > 0 else 0.0

    total = 0.0
    for k in _support(p, q):
        a, b = p.get(k), q.get(k)
        m = 0.5 * (a + b)
        total += 0.5 * _kl_to_mid(a, m) + 0.5 * _kl_to_mid(b, m)
    return max(0.0, min(1.0, total))


def mae(p: Distribution, q: Distribution) -> float:
    """Mean absolute difference over the support union."""
    keys = _support(p, q)
    return sum(abs(p.get(k) - q.get(k)) for k in keys) / len(keys)


def weighted_jaccard(p: Distribution, q: Distribution) -> float:
    """Σ min(p, q) / Σ max(p, q)."""
    keys = _support(p, q)
    num = sum(min(p.get(k), q.get(k)) for k in keys)
    den = sum(max(p.get(k), q.get(k)) for k in keys)
    return num / den if den > 0 else 1.0


def compare(p: Distribution, q: Distribution) -> dict[str, float]:
    return {
        "tvd": tvd(p, q),
        "jsd": jsd(p, q),
        "mae": mae(p, q),
        "weighted_jaccard": weighted_jaccard(p, q),
    }
