import pytest

from quant_core.distributions import Distribution, DistributionError


def test_from_counts_strips_register_spaces_and_normalizes():
    d = Distribution.from_counts({"01 1": 3, "011": 1, "10 0": 4}, 3)
    assert d.shots == 8
    assert d.probs == {"011": 0.5, "100": 0.5}


def test_from_probabilities_drops_tiny_values_and_renormalizes():
    d2 = Distribution.from_probabilities({"00": 1.0, "11": 1e-14}, 2)
    assert d2.probs == {"00": 1.0} and d2.shots is None


@pytest.mark.parametrize(
    "probs,bits",
    [({"0": 0.7}, 1), ({"0": 1.2, "1": -0.2}, 1), ({"01": 1.0}, 1), ({"0a": 1.0}, 2), ({"0": float("nan")}, 1)],
)
def test_validation_rejects_bad_input(probs, bits):
    with pytest.raises(DistributionError):
        Distribution(num_bits=bits, probs=probs)


def test_normalization_tolerance():
    Distribution(num_bits=1, probs={"0": 0.5, "1": 0.5 + 5e-7})
    with pytest.raises(DistributionError):
        Distribution(num_bits=1, probs={"0": 0.5, "1": 0.5 + 5e-6})


def test_dict_round_trip_is_stable():
    d = Distribution.from_counts({"10": 1, "01": 2}, 2)
    data = d.to_dict()
    assert list(data["probs"]) == ["01", "10"]
    assert data["bit_order"] == "little-endian"
    back = Distribution.from_dict(data)
    assert back.shots == d.shots and back.num_bits == d.num_bits
    assert back.probs == pytest.approx(d.probs, abs=1e-12)
    assert back.to_dict() == data


def test_from_dict_rejects_unknown_version():
    with pytest.raises(DistributionError):
        Distribution.from_dict({"format_version": "99", "num_bits": 1, "probs": {"0": 1.0}})
