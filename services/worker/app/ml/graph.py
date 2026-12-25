"""GNN input from a transpiled circuit (KD-05).

* **Node** = a gate or a measurement (on physical qubits).
* **Edge** = two consecutive operations on the same qubit wire (DAG, forward).
* **Wire** = every physical qubit the circuit touches; measured classical bits attach to wires.

Node features come only from the gate itself and the *reported* calibration: gate type,
angle, the relevant qubit/coupler errors, T1/T2, measurement errors, frequency proximity
to neighbours (crosstalk exposure) and which two-qubit gate on the same coupler this is
(coherent error build-up). Hidden drift and systematic values are not used.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from app.ml.features import DeviceTable, RunView

GATE_TYPES = ["rz", "sx", "x", "2q", "measure", "other"]
_TWO_Q = {"cx", "ecr", "cz"}

NODE_FEATURES = [
    *(f"is_{g}" for g in GATE_TYPES),
    "sin_angle", "cos_angle",
    "err_1q", "err_2q", "sqrt_err_2q",
    "ro_err", "ro_p01", "ro_p10",
    "t1_100us", "t2_100us",
    "zz_exposure", "edge_occurrence", "layer_frac",
]


@dataclass
class CircuitGraph:
    x: np.ndarray            # (node, len(NODE_FEATURES))
    edge_src: np.ndarray     # (edge,)
    edge_dst: np.ndarray
    wire_node: np.ndarray    # (node-wire pair,) node index
    wire_index: np.ndarray   # same length, local wire index
    num_wires: int
    clbit_wire: np.ndarray   # (classical bit,) local wire index; -1 if unmeasured


def _gate_type(name: str, nq: int) -> str:
    if name in _TWO_Q or nq == 2:
        return "2q"
    return name if name in GATE_TYPES else "other"


def build_graph(view: RunView, table: DeviceTable | None = None) -> CircuitGraph:
    table = table or view.table
    tr = view.run.transpile
    ops = tr.get("ops")
    if ops is None:
        raise ValueError("Veri setinde 'ops' yok; veri setini format 4 ile yeniden üretin.")

    wires: dict[int, int] = {}
    last_on_wire: dict[int, int] = {}
    layer_on_wire: dict[int, int] = {}
    edge_seen: dict[tuple[int, int], int] = {}
    rows, src, dst, w_node, w_idx, layers = [], [], [], [], [], []

    for node, (name, qubits, extra) in enumerate(ops):
        gtype = _gate_type(name, len(qubits))
        feat = dict.fromkeys(NODE_FEATURES, 0.0)
        feat[f"is_{gtype}"] = 1.0
        angle = extra[0] if (extra and name != "measure") else 0.0
        feat["sin_angle"], feat["cos_angle"] = math.sin(angle), math.cos(angle)

        cals = [table.qubits.get(q, {}) for q in qubits]
        t1 = [c.get("t1_us") for c in cals if c.get("t1_us")]
        t2 = [c.get("t2_us") for c in cals if c.get("t2_us")]
        feat["t1_100us"] = (sum(t1) / len(t1) / 100) if t1 else 0.0
        feat["t2_100us"] = (sum(t2) / len(t2) / 100) if t2 else 0.0

        if gtype == "2q":
            edge = tuple(sorted(qubits))
            err = table.edges.get(edge, 0.0)
            feat["err_2q"], feat["sqrt_err_2q"] = err, math.sqrt(err)
            edge_seen[edge] = edge_seen.get(edge, 0) + 1
            feat["edge_occurrence"] = edge_seen[edge] / 10
            feat["zz_exposure"] = 0.01 * sum(
                table.inv_detuning(x, c)
                for x in qubits for c in table.neighbours.get(x, ()) if c not in qubits
            )
        elif gtype == "measure":
            c = cals[0]
            feat["ro_err"] = c.get("readout_error") or 0.0
            feat["ro_p01"] = c.get("prob_meas1_prep0") or feat["ro_err"]
            feat["ro_p10"] = c.get("prob_meas0_prep1") or feat["ro_err"]
        else:
            feat["err_1q"] = table.gate_1q.get(qubits[0], 0.0)

        layer = 1 + max((layer_on_wire.get(q, 0) for q in qubits), default=0)
        for q in qubits:
            if q not in wires:
                wires[q] = len(wires)
            if q in last_on_wire:
                src.append(last_on_wire[q])
                dst.append(node)
            last_on_wire[q] = node
            layer_on_wire[q] = layer
            w_node.append(node)
            w_idx.append(wires[q])
        layers.append(layer)
        rows.append([feat[k] for k in NODE_FEATURES])

    depth = max(layers, default=1)
    x = np.array(rows, dtype=np.float32).reshape(len(rows), len(NODE_FEATURES))
    x[:, NODE_FEATURES.index("layer_frac")] = np.array(layers, dtype=np.float32) / depth

    measured = tr.get("measured_qubits") or []
    clbit_wire = np.array([wires.get(q, -1) if q is not None else -1 for q in measured], dtype=np.int64)
    return CircuitGraph(
        x=x,
        edge_src=np.array(src, dtype=np.int64),
        edge_dst=np.array(dst, dtype=np.int64),
        wire_node=np.array(w_node, dtype=np.int64),
        wire_index=np.array(w_idx, dtype=np.int64),
        num_wires=len(wires),
        clbit_wire=clbit_wire,
    )
