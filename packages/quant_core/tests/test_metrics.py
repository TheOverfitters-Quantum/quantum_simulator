import pytest

from quant_core import metrics as M
from quant_core.distributions import Distribution


def D(probs):
    return Distribution(num_bits=len(next(iter(probs))), probs=probs)


def test_identical():
    p = D({"00": 0.25, "01": 0.25, "11": 0.5})
    assert M.compare(p, p) == pytest.approx({"tvd": 0, "jsd": 0, "mae": 0, "weighted_jaccard": 1})


def test_disjoint():
    r = M.compare(D({"00": 1.0}), D({"11": 1.0}))
    assert r["tvd"] == pytest.approx(1)
    assert r["jsd"] == pytest.approx(1)
    assert r["weighted_jaccard"] == pytest.approx(0)
    assert r["mae"] == pytest.approx(1)


def test_hand_computed_example():
    p, q = D({"0": 0.8, "1": 0.2}), D({"0": 0.6, "1": 0.4})
    assert M.tvd(p, q) == pytest.approx(0.2)
    assert M.mae(p, q) == pytest.approx(0.2)
    assert M.weighted_jaccard(p, q) == pytest.approx(0.8 / 1.2)
    # JSD: m = (0.7, 0.3)
    import math
    kl = lambda a, m: sum(x * math.log2(x / y) for x, y in zip(a, m))
    expected = 0.5 * kl([0.8, 0.2], [0.7, 0.3]) + 0.5 * kl([0.6, 0.4], [0.7, 0.3])
    assert M.jsd(p, q) == pytest.approx(expected)


def test_symmetric():
    p, q = D({"00": 0.5, "10": 0.5}), D({"00": 0.1, "01": 0.9})
    for fn in (M.tvd, M.jsd, M.mae, M.weighted_jaccard):
        assert fn(p, q) == pytest.approx(fn(q, p))


def test_bit_mismatch():
    with pytest.raises(ValueError):
        M.tvd(D({"0": 1.0}), D({"00": 1.0}))
