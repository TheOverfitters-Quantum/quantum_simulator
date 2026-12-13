"""Training domain of a model bundle and the guard applied outside it (KD-15, KD-16).

A bundle records which devices and circuit sizes it was trained on. Every prediction
is tagged against that domain:

* device: ``seen`` (a training device), ``unseen`` (same two-qubit gate, no larger
  than the largest training device), ``larger`` (same gate, more qubits) or
  ``new_gate`` (a two-qubit gate the training devices did not have, e.g. ECR, CZ);
* circuit: ``in_range`` (at most the largest training circuit) or ``larger``.

KD-15 measured what breaks outside the domain, and the guard follows it:

* The GBM residual learned the training devices' feature distribution and slightly
  hurts elsewhere, while the twin's knowledge comes from the device's own
  calibration and carries over. Outside the domain the twin alone is served.
* The run-level 90% bound under-covers larger circuits (the expected error saturates
  with circuit size); the wider device-level bound holds. For larger circuits the
  device-level bound is served as the upper bound.

A device adapted with a few measured runs (KD-17) is served the adapted twin alone,
inside the domain too: the GBM residual learned what the *unadapted* twin missed on
the training devices, and on top of the adapted twin it slightly hurts.

The rule has no fitted parameters: it only switches between outputs the bundle
already computes.
"""
from __future__ import annotations

from functools import lru_cache

TWO_Q_GATES = ("cx", "ecr", "cz")


@lru_cache(maxsize=None)
def _profile(device_id: str) -> tuple[int, tuple[str, ...]]:
    from quant_core.calibration import get_backend

    backend = get_backend(device_id)
    gates = tuple(sorted(g for g in backend.target.operation_names if g in TWO_Q_GATES))
    return backend.num_qubits, gates


def device_profile(device_id: str) -> dict:
    """Size and native two-qubit gate(s) of a device, from its backend."""
    num_qubits, gates = _profile(device_id)
    return {"num_qubits": num_qubits, "two_qubit_gates": list(gates)}


def training_domain(meta: dict) -> dict:
    """What a bundle was trained on, from its metadata (no dataset needed)."""
    devices = list(meta["training"]["devices"])
    profiles = {d: device_profile(d) for d in devices}
    sizes = [p["num_qubits"] for p in profiles.values()]
    return {
        "devices": devices,
        "max_circuit_qubits": int(meta["training"]["dataset_config"]["max_qubits"]),
        "device_qubits": [min(sizes), max(sizes)],
        "two_qubit_gates": sorted({g for p in profiles.values() for g in p["two_qubit_gates"]}),
    }


def classify(device_id: str, num_qubits: int, domain: dict, profile: dict | None = None) -> dict:
    """Where one (circuit, device) falls relative to the training data."""
    profile = profile or device_profile(device_id)
    if device_id in domain["devices"]:
        device = "seen"
    elif not set(profile["two_qubit_gates"]) <= set(domain["two_qubit_gates"]):
        device = "new_gate"
    elif profile["num_qubits"] > domain["device_qubits"][1]:
        device = "larger"
    else:
        device = "unseen"
    circuit = "in_range" if num_qubits <= domain["max_circuit_qubits"] else "larger"
    return {"device": device, "circuit": circuit}


def policy(tags: dict, adapted: bool = False) -> dict:
    """What to serve for a run with these domain tags.

    ``correction``: ``twin_gbm`` inside the domain, ``twin`` outside it or on a
    device adapted with measured runs (KD-17).
    ``bound``: ``run`` (the run-level conformal bound) for circuits in range,
    ``device`` (the device-level bound) for larger circuits.
    """
    inside = tags["device"] in ("seen", "unseen") and tags["circuit"] == "in_range"
    return {
        "in_domain": inside,
        "correction": "twin_gbm" if inside and not adapted else "twin",
        "bound": "run" if tags["circuit"] == "in_range" else "device",
    }
