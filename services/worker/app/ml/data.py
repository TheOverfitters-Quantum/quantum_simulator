"""Dataset loading and integrity checks."""
from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from quant_core.distributions import Distribution

SUPPORTED_FORMATS = {"4"}


class DatasetError(ValueError):
    pass


@dataclass
class Run:
    """One (circuit, device, drift) sample; distributions are ``Distribution`` objects."""

    run_id: str
    circuit_id: str
    family: str
    device_id: str
    drift_id: str
    shots: int
    transpile: dict
    circuit_features: dict
    ideal: Distribution
    baseline: Distribution
    reference: Distribution


@dataclass
class Dataset:
    manifest: dict
    calibrations: dict[str, dict]
    runs: list[Run]
    circuits_qasm: dict[str, str] = None  # for analysis (the oracle) only

    @property
    def devices(self) -> list[str]:
        return sorted(self.calibrations)


def _read_jsonl(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_dataset(path: Path | str, verify: bool = True) -> Dataset:
    root = Path(path)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if str(manifest.get("dataset_format_version")) not in SUPPORTED_FORMATS:
        raise DatasetError(
            f"Veri seti format sürümü {manifest.get('dataset_format_version')} desteklenmiyor "
            f"(desteklenen: {sorted(SUPPORTED_FORMATS)}). Veri setini yeniden üretin."
        )
    if verify:
        for name, info in manifest["files"].items():
            if _sha256(root / name) != info["sha256"]:
                raise DatasetError(f"{name} manifest ile uyuşmuyor (sha256).")

    circuits = {c["circuit_id"]: c for c in _read_jsonl(root / "circuits.jsonl")}
    calibrations = {c["device_id"]: c for c in _read_jsonl(root / "calibrations.jsonl")}
    runs = []
    for r in _read_jsonl(root / "runs.jsonl.gz"):
        c = circuits[r["circuit_id"]]
        runs.append(
            Run(
                run_id=r["run_id"],
                circuit_id=r["circuit_id"],
                family=c["family"],
                device_id=r["device_id"],
                drift_id=r["drift_id"],
                shots=r["shots"],
                transpile=r["transpile"],
                circuit_features=c["features"],
                ideal=Distribution.from_dict(c["ideal"]),
                baseline=Distribution.from_dict(r["baseline"]),
                reference=Distribution.from_dict(r["reference"]),
            )
        )
    qasm = {cid: c["qasm"] for cid, c in circuits.items()}
    return Dataset(manifest=manifest, calibrations=calibrations, runs=runs, circuits_qasm=qasm)
