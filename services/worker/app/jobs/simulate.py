"""The simulation part of a job: ideal (FR-07) and baseline (FR-08) distributions.

Other kinds in ``kinds`` (``prediction``) are left to the caller (runner.py).

Pure computation, no database or queue: the same inputs give the same output.
The baseline is transpiled with the analysis session's transpiler settings, so the
physical layout is the one the user saw at validation.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

from quant_core import simulation as S
from quant_core.calibration import get_backend
from quant_core.circuits import parse_qasm, require_measurement, transpile_for_device
from quant_core.distributions import Distribution
from quant_core.metrics import compare


@dataclass
class SimulationOutput:
    distributions: dict[str, Distribution]
    metrics: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)


def simulate(
    qasm: str,
    device_id: str,
    kinds: list[str],
    shots: int,
    seed: int,
    optimization_level: int,
    seed_transpiler: int,
    expected_layout: Optional[list[int]] = None,
) -> SimulationOutput:
    qc = parse_qasm(qasm)
    require_measurement(qc)
    out = SimulationOutput({}, info={"timings_s": {}})
    if "ideal" in kinds:
        t = time.perf_counter()
        out.distributions["ideal"] = S.ideal_distribution(qc, seed=seed)
        out.info["timings_s"]["ideal"] = round(time.perf_counter() - t, 4)
    if "baseline" in kinds:
        t = time.perf_counter()
        tr = transpile_for_device(qc, get_backend(device_id), optimization_level, seed_transpiler)
        noise = S.baseline_noise_model(device_id)  # cached per process
        out.info["timings_s"]["transpile_and_noise_model"] = round(time.perf_counter() - t, 4)
        t = time.perf_counter()
        out.distributions["baseline"] = S.run_noisy(tr.circuit, noise, qc.num_clbits, shots=shots, seed=seed)
        out.info["timings_s"]["baseline"] = round(time.perf_counter() - t, 4)
        out.info["initial_layout"] = tr.initial_layout
        out.info["layout_matches_session"] = expected_layout is None or tr.initial_layout == list(expected_layout)
    if {"ideal", "baseline"} <= out.distributions.keys():
        out.metrics["baseline_vs_ideal"] = compare(out.distributions["baseline"], out.distributions["ideal"])
    return out
