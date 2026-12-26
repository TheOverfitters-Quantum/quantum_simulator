import pytest
import dataclasses
import gzip
import json

from app.dataset import DatasetConfig, build_dataset, main

CONFIG = DatasetConfig(
    devices=("fake_lima", "fake_manila"),
    max_qubits=3,
    instances=1,
    drifts_per_device=2,
    shots=512,
    families=("basis", "bell", "ghz"),
)


def _read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def test_dataset_files_and_manifest(tmp_path):
    manifest = build_dataset(CONFIG, tmp_path, log=lambda *_: None)
    on_disk = json.loads((tmp_path / "manifest.json").read_text())
    assert on_disk["files"] == manifest["files"]

    circuits = _read(tmp_path / "circuits.jsonl")
    runs = _read(tmp_path / "runs.jsonl.gz")
    drifts = _read(tmp_path / "drifts.jsonl")
    # basis n=1..3 + bell + ghz n=3 = 5 circuits; 2 devices × 2 drifts
    assert len(circuits) == 5
    assert len(runs) == 5 * 2 * 2
    assert len(drifts) == 4
    assert manifest["files"]["runs.jsonl.gz"]["rows"] == len(runs)
    assert set(manifest["devices"]) == {"fake_lima", "fake_manila"}
    assert manifest["hidden_files"] == ["drifts.jsonl", "systematics.jsonl"]

    run = runs[0]
    assert {"baseline", "reference", "metrics", "transpile", "seeds"} <= set(run)
    assert run["drift_id"] in {d["drift_id"] for d in drifts}
    assert "circuit" not in run["transpile"]
    assert sum(run["reference"]["probs"].values()) == __import__("pytest").approx(1.0)
    # no hidden drift information in the ML inputs
    assert "readout" not in json.dumps(run)


def test_dataset_is_byte_reproducible(tmp_path):
    a = build_dataset(CONFIG, tmp_path / "a", log=lambda *_: None)
    b = build_dataset(CONFIG, tmp_path / "b", log=lambda *_: None)
    assert a == b
    assert (tmp_path / "a" / "runs.jsonl.gz").read_bytes() == (tmp_path / "b" / "runs.jsonl.gz").read_bytes()


def test_capacity_skip_and_cli(tmp_path):
    main(["--out", str(tmp_path), "--devices", "fake_armonk", "--max-qubits", "2",
          "--instances", "1", "--drifts", "1", "--shots", "128", "--families", "basis,bell"])
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    # fake_armonk has 1 qubit: basis n=2 and bell are skipped
    assert {s["circuit_id"] for s in manifest["skipped"]} == {"basis_n2_i0", "bell_n2_i0"}
    assert manifest["files"]["runs.jsonl.gz"]["rows"] == 1


def test_scenario_flag_is_recorded_in_manifest(tmp_path):
    main(["--out", str(tmp_path), "--devices", "fake_lima", "--max-qubits", "2",
          "--instances", "1", "--drifts", "1", "--shots", "128", "--families", "bell",
          "--scenario", "incoherent"])
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    spec = manifest["config"]["systematic_spec"]
    assert spec["coherent_gate"] == "none" and spec["incoherent_depol"] > 0


def test_scaled_spec_for_sensitivity_analysis():
    from app.dataset import _scaled_spec
    from quant_core import simulation as S

    base = S.SystematicSpec()
    assert _scaled_spec(base) is base                                   # defaults: unchanged
    assert _scaled_spec(base, 0.0).enabled is False
    double = _scaled_spec(base, 2.0, sigma=0.6)
    assert double.cx_overrotation == 2 * base.cx_overrotation
    assert double.zz_strength == 2 * base.zz_strength
    assert double.persistent_sigma == 0.6 and double.overrotation_max == base.overrotation_max
    with pytest.raises(ValueError):
        _scaled_spec(base, -1.0)


def test_systematic_scale_flag(tmp_path):
    main(["--out", str(tmp_path), "--devices", "fake_lima", "--max-qubits", "2",
          "--instances", "1", "--drifts", "1", "--shots", "128", "--families", "bell",
          "--systematic-scale", "0"])
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["config"]["systematic_spec"]["enabled"] is False
    row = json.loads((tmp_path / "systematics.jsonl").read_text().splitlines()[0])
    assert not row["overrotation"] and not row["zz"]


def test_merge_equals_single_build(tmp_path):
    from app.dataset import merge_datasets

    build_dataset(CONFIG, tmp_path / "joint", log=lambda *_: None)
    for device in CONFIG.devices:
        build_dataset(dataclasses.replace(CONFIG, devices=(device,)), tmp_path / device, log=lambda *_: None)
    merged = merge_datasets([tmp_path / d for d in CONFIG.devices], tmp_path / "merged", log=lambda *_: None)
    assert merged == json.loads((tmp_path / "joint" / "manifest.json").read_text())
    for name in ["manifest.json", "circuits.jsonl", "calibrations.jsonl", "drifts.jsonl",
                 "systematics.jsonl", "runs.jsonl.gz"]:
        assert (tmp_path / "merged" / name).read_bytes() == (tmp_path / "joint" / name).read_bytes(), name


def test_merge_rejects_mismatched_parts(tmp_path, capsys):
    from app.dataset import DatasetMergeError, merge_datasets

    quiet = lambda *_: None  # noqa: E731
    build_dataset(dataclasses.replace(CONFIG, devices=("fake_lima",)), tmp_path / "lima", log=quiet)
    build_dataset(dataclasses.replace(CONFIG, devices=("fake_manila",), shots=256), tmp_path / "manila", log=quiet)
    with pytest.raises(DatasetMergeError, match="shots|config"):
        merge_datasets([tmp_path / "lima", tmp_path / "manila"], tmp_path / "out", log=quiet)
    with pytest.raises(DatasetMergeError, match="fake_lima"):
        merge_datasets([tmp_path / "lima", tmp_path / "lima"], tmp_path / "out", log=quiet)

    # a tampered part is refused before anything is written
    runs = tmp_path / "lima" / "runs.jsonl.gz"
    runs.write_bytes(runs.read_bytes() + b"x")
    with pytest.raises(SystemExit):
        main(["merge", "--out", str(tmp_path / "out2"), str(tmp_path / "lima")])
    assert "sha256" in capsys.readouterr().err
    assert not (tmp_path / "out2").exists()
