"""Grup bazlı değerlendirme (KD-05).

Rastgele satır bölmesi aynı devreyi veya cihazı hem eğitimde hem testte bırakır ve
sonucu şişirir. Bu yüzden bölme her zaman bir grup üzerinden yapılır:

| ``--split`` | Test kümesinde ne yeni? | Soru |
|---|---|---|
| ``device`` | cihaz (leave-device-out) | Hiç görmediği cihaza genelleşiyor mu? **Ana sonuç.** |
| ``circuit`` | devre | Hiç görmediği devreye genelleşiyor mu? |
| ``family`` | devre ailesi | Farklı yapıdaki devrelere genelleşiyor mu? |
| ``drift`` | drift örneği | Aynı cihazın başka bir gününe genelleşiyor mu? |

Karşılaştırılan yöntemler (hepsi referansa uzaklıkla ölçülür):

* ``baseline`` — Qiskit Aer, bildirilen kalibrasyon
* ``readout_fix`` — baseline + analitik asimetrik readout düzeltmesi (ML değil)
* ``gbm`` — ``readout_fix`` üstüne gradient boosting düzeltmesi (özet özellikler)
* ``mlp`` — aynı sinir ağı skorlayıcısı, graf olmadan (özet özellikler)
* ``gnn`` — devre DAG'ı üzerinde GNN + aynı skorlayıcı; ``gnn − mlp`` farkı devre
  yapısının katkısıdır
* ``gnn_gbm`` — hibrit: GNN, GBM tahmininin üstüne kalan farkı öğrenir
* ``twin`` — öğrenilmiş gürültü modeli: hata parametrelerini bildirilen kalibrasyondan
  tahmin eder, dağılımı Qiskit Aer hesaplar (bkz. ``twin.py``)
* ``twin_gbm`` / ``twin_gnn`` — twin tahmininin üstüne GBM / GNN artık düzeltmesi.
  Twin'in yalnızca ~10 parametresi olduğundan eğitim kümesindeki tahminleri doğrudan
  kullanılır (aşırı uyum ihmal edilebilir).
* ``--uncertainty M`` — for model M, also an expected error and a conformal upper
  bound per run (FR-10, see ``uncertainty.py``), trained on out-of-fold errors
* ``oracle`` (``--oracle``) — model değil; gizli çarpanlar ve drift dışındaki her
  şeyi bilen tavan (bkz. ``oracle.py``)

``floor``: referansın kendisi sonlu shot ile örneklendiği için mükemmel bir tahmin
bile sıfır TVD alamaz; bu sütun o beklenen gürültü tabanıdır.

Örnek::

    python -m app.ml.evaluate --data ../../data/datasets/v1 --split device --out report.json
"""
from __future__ import annotations

import argparse
import math
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from app.ml.data import load_dataset
from app.ml.features import RunView, build_views, rebase_views
from app.ml import uncertainty as U
from app.ml.models import CorrectionModel, ErrorLevelModel
from app.ml.uncertainty import shot_noise_floor
from quant_core.metrics import jsd, tvd

SPLITS = ("device", "circuit", "family", "drift")
BASE_METHODS = ("baseline", "readout_fix")
MODELS = ("gbm", "mlp", "gnn", "gnn_gbm", "twin", "twin_gbm", "twin_gnn")


def group_key(view: RunView, by: str) -> str:
    r = view.run
    return {"device": r.device_id, "circuit": r.circuit_id, "family": r.family, "drift": r.drift_id}[by]


def folds(views: list[RunView], by: str, n_folds: int):
    if by not in SPLITS:
        raise ValueError(f"Bilinmeyen split: {by}")
    groups = np.array([group_key(v, by) for v in views])
    k = min(n_folds, len(set(groups)))
    if k < 2:
        raise ValueError(f"'{by}' bölmesi için en az 2 farklı grup gerekir.")
    return GroupKFold(n_splits=k).split(np.zeros(len(views)), groups=groups), k


def _make_model(name: str, seed: int, overrides: dict | None = None, context: dict | None = None):
    if name == "gbm":
        return CorrectionModel(seed=seed)
    if name == "twin":
        from app.ml.twin import LearnedTwin

        if not context:
            raise ValueError("twin modeli devre QASM'larına ve kalibrasyonlara ihtiyaç duyar (context).")
        return LearnedTwin(context["qasm"], context["calibrations"], seed=seed, **context.get("twin", {}))
    from app.ml.gnn import NeuralCorrectionModel  # torch yalnızca gerektiğinde

    prior = "gbm" if name == "gnn_gbm" else "readout_fix"
    return NeuralCorrectionModel(use_graph=name.startswith("gnn"), prior=prior, seed=seed, **(overrides or {}))


def evaluate(
    views: list[RunView],
    by: str = "device",
    n_folds: int = 5,
    seed: int = 0,
    models: tuple[str, ...] = ("gbm",),
    log=print,
    neural_overrides: dict | None = None,
    oracle=None,
    context: dict | None = None,
    uncertainty: str | None = None,
    alpha: float = 0.1,
) -> dict:
    if uncertainty is not None and uncertainty not in models:
        raise ValueError(f"--uncertainty {uncertainty} must be one of the evaluated models.")
    per_run: list[dict] = []
    laws: list[dict] = []
    split_iter, k = folds(views, by, n_folds)
    for fold, (train_idx, test_idx) in enumerate(split_iter):
        started = time.monotonic()
        train = [views[i] for i in train_idx]
        test = [views[i] for i in test_idx]
        level = ErrorLevelModel(seed=seed).fit(
            train, np.array([tvd(v.run.ideal, v.run.reference) for v in train])
        )
        levels = level.predict(test)
        preds = {}
        consumed = {}  # model -> (train views, test views, model that consumes them)
        twin_cache: dict = {}

        def _twin():
            if "model" not in twin_cache:
                t0 = time.monotonic()
                twin = _make_model("twin", seed, neural_overrides, context).fit(train)
                twin_cache["model"] = twin
                twin_cache["test"] = twin.predict(test)
                laws.append({"fold": fold, **twin.learned_law()})
                log(f"    twin (eğitim): {time.monotonic() - t0:.1f} s")
            return twin_cache

        for name in models:
            t0 = time.monotonic()
            if name == "twin":
                preds[name] = _twin()["test"]
            elif name.startswith("twin_"):
                tc = _twin()
                if "train_views" not in tc:
                    tc["train_views"] = rebase_views(train, tc["model"].predict(train))
                    tc["test_views"] = rebase_views(test, tc["test"])
                base_name = name.split("_", 1)[1]
                residual = _make_model(base_name, seed, neural_overrides, context).fit(tc["train_views"])
                preds[name] = residual.predict(tc["test_views"])
                consumed[name] = (tc["train_views"], tc["test_views"], base_name)
            else:
                preds[name] = _make_model(name, seed, neural_overrides, context).fit(train).predict(test)
                consumed[name] = (train, test, name)
            log(f"    {name}: {time.monotonic() - t0:.1f} s")
        unc = None
        if uncertainty is not None:
            t0 = time.monotonic()
            unc = _uncertainty_fold(train, test, preds[uncertainty], *consumed[uncertainty],
                                    seed=seed, alpha=alpha, overrides=neural_overrides, context=context)
            log(f"    uncertainty ({uncertainty}): {time.monotonic() - t0:.1f} s")
        for i, (v, lvl) in enumerate(zip(test, levels)):
            r = v.run
            ref = r.reference
            dists = {"baseline": r.baseline, "readout_fix": v.fix, **{m: preds[m][i] for m in models}}
            if oracle is not None:
                dists["oracle"] = oracle.predict(r)
            per_run.append(
                {
                    "fold": fold,
                    "run_id": r.run_id,
                    "device_id": r.device_id,
                    "family": r.family,
                    "num_qubits": r.circuit_features["num_qubits"],
                    "floor": shot_noise_floor(ref, r.shots),
                    "tvd": {m: tvd(d, ref) for m, d in dists.items()},
                    "jsd": {m: jsd(d, ref) for m, d in dists.items()},
                    "error_level": {
                        "true": tvd(r.ideal, ref),
                        "baseline": tvd(r.ideal, r.baseline),
                        "readout_fix": tvd(r.ideal, v.fix),
                        "level_gbm": float(lvl),
                    },
                    **({"uncertainty": unc[i]} if unc is not None else {}),
                }
            )
        log(f"  fold {fold + 1}/{k}: {len(train)} eğitim, {len(test)} test run, {time.monotonic() - started:.1f} s")
    report = summarize(per_run, by, k, tuple(models) + (("oracle",) if oracle is not None else ()))
    if laws:
        report["twin_learned_law"] = laws
    if uncertainty is not None:
        report["uncertainty"] = summarize_uncertainty(per_run, uncertainty, alpha)
    return report


def _uncertainty_fold(train, test, test_preds, train_views, test_views, base, *, seed, alpha, overrides, context):
    """Fit the uncertainty model on out-of-fold errors of ``base`` over the training
    devices, then score the test predictions. ``train``/``test`` are the original
    views (their ``fix`` is the analytic readout fix)."""
    oof = U.out_of_fold(train_views, lambda: _make_model(base, seed, overrides, context))
    X_tr = np.vstack([U.features(v, p, o.fix) for v, p, o in zip(train_views, oof, train)])
    errors = np.array([tvd(p, v.run.reference) for p, v in zip(oof, train_views)])
    groups = np.array([v.run.device_id for v in train_views])
    model = U.UncertaintyModel(seed=seed, alpha=alpha).fit(X_tr, errors, groups)
    X_te = np.vstack([U.features(v, p, o.fix) for v, p, o in zip(test_views, test_preds, test)])
    expected, upper, upper_dev = model.predict_bounds(X_te)
    floors = X_te[:, len(U.RUN_FEATURES) + U.DISAGREEMENT_FEATURES.index("floor_pred")]
    rel = U.reliability(expected, floors)
    out = []
    for i, (v, p) in enumerate(zip(test, test_preds)):
        out.append({
            "expected": float(expected[i]),
            "upper": float(upper[i]),
            "upper_device": float(upper_dev[i]),
            "reliability": float(rel[i]),
            "true": tvd(p, v.run.reference),
            "floor": float(floors[i]),
            # simple scores the learned one should beat at ranking errors
            "naive": {
                "floor": float(floors[i]),
                "noise_level": tvd(v.run.ideal, p),
                "disagreement": float(X_te[i, len(U.RUN_FEATURES)]),
            },
        })
    return out


def summarize_uncertainty(per_run: list[dict], model: str, alpha: float) -> dict:
    rows = [r["uncertainty"] for r in per_run]
    by_device = defaultdict(list)
    for r in per_run:
        by_device[r["device_id"]].append(r["uncertainty"])
    devices = {d: U.summarize(rs) for d, rs in sorted(by_device.items())}
    target = 1 - alpha

    def spread(key):
        cov = [b[key] for b in devices.values()]
        return {
            "min": float(min(cov)),
            "max": float(max(cov)),
            # with a finite device, exact (1-alpha) is noisy; allow one binomial s.e.
            "share_of_devices_ok": float(np.mean([
                c >= target - math.sqrt(target * (1 - target) / b["runs"]) for c, b in zip(cov, devices.values())
            ])),
        }

    return {
        "model": model,
        "alpha": alpha,
        "overall": U.summarize(rows),
        "device_coverage": spread("coverage"),
        "device_coverage_device_bound": spread("coverage_device_bound"),
        "by_device": devices,
    }


def _mean(rows, path):
    vals = [path(r) for r in rows]
    return float(np.mean(vals)) if vals else float("nan")


def _summary_block(rows: list[dict], models: tuple[str, ...]) -> dict:
    methods = BASE_METHODS + models
    out = {"runs": len(rows), "floor": _mean(rows, lambda r: r["floor"])}
    for metric in ("tvd", "jsd"):
        out[metric] = {m: _mean(rows, lambda r, m=m: r[metric][m]) for m in methods}
    base, fix = out["tvd"]["baseline"], out["tvd"]["readout_fix"]
    out["tvd_improvement_vs_baseline"] = {m: (1 - out["tvd"][m] / base) if base > 0 else 0.0 for m in methods}
    out["tvd_improvement_vs_readout_fix"] = {m: (1 - out["tvd"][m] / fix) if fix > 0 else 0.0 for m in methods}
    # Kaçırılabilir hata: tabanın üstünde kalan kısmın ne kadarı kapatıldı.
    gap = base - out["floor"]
    out["gap_closed"] = {m: (base - out["tvd"][m]) / gap if gap > 0 else 0.0 for m in methods}
    out["error_level_mae"] = {
        m: _mean(rows, lambda r, m=m: abs(r["error_level"][m] - r["error_level"]["true"]))
        for m in ("baseline", "readout_fix", "level_gbm")
    }
    out["wins_vs_readout_fix"] = {
        m: _mean(rows, lambda r, m=m: float(r["tvd"][m] < r["tvd"]["readout_fix"])) for m in models
    }
    return out


def summarize(per_run: list[dict], by: str, k: int, models: tuple[str, ...] = ("gbm",)) -> dict:
    by_family, by_device = defaultdict(list), defaultdict(list)
    for r in per_run:
        by_family[r["family"]].append(r)
        by_device[r["device_id"]].append(r)
    return {
        "split": by,
        "folds": k,
        "models": list(models),
        "overall": _summary_block(per_run, models),
        "by_family": {f: _summary_block(rs, models) for f, rs in sorted(by_family.items())},
        "by_device": {d: _summary_block(rs, models) for d, rs in sorted(by_device.items())},
    }


def format_report(report: dict) -> str:
    models = tuple(report.get("models", ["gbm"]))
    methods = BASE_METHODS + models
    lines = [f"Split: {report['split']} ({report['folds']} fold) — referansa ortalama TVD"]
    lines.append(f"{'':16}{'run':>6}{'floor':>8}" + "".join(f"{m:>12}" for m in methods))

    def row(name, b):
        t = b["tvd"]
        lines.append(f"{name:16}{b['runs']:>6}{b['floor']:>8.4f}" + "".join(f"{t[m]:>12.4f}" for m in methods))

    row("TOPLAM", report["overall"])
    for f, b in report["by_family"].items():
        row(f"  {f}", b)
    imp = report["overall"]["tvd_improvement_vs_readout_fix"]
    lines.append("readout_fix'e göre iyileşme: " + ", ".join(f"{m} {imp[m]:.1%}" for m in models))
    e = report["overall"]["error_level_mae"]
    lines.append(
        f"Hata seviyesi (ideal→gerçek TVD) MAE: baseline {e['baseline']:.4f}, "
        f"readout_fix {e['readout_fix']:.4f}, gbm {e['level_gbm']:.4f}"
    )
    u = report.get("uncertainty")
    if u:
        o = u["overall"]
        naive = ", ".join(f"{k} {v:.2f}" for k, v in o["spearman_naive"].items())
        lines.append(
            f"Belirsizlik ({u['model']}): Spearman {o['spearman']:.2f} (basit: {naive}); "
            f"MAE {o['mae']:.4f}; %{(1 - u['alpha']) * 100:.0f} sınır kapsaması {o['coverage']:.1%} "
            f"(cihaz bazında {u['device_coverage']['min']:.0%}–{u['device_coverage']['max']:.0%}); "
            f"cihaz düzeyi sınır: kapsama {o['coverage_device_bound']:.1%}, en kötü cihaz "
            f"{u['device_coverage_device_bound']['min']:.0%}, ort. genişlik {o['mean_upper_device_bound']:.4f} "
            f"(run düzeyi {o['mean_upper']:.4f}); "
            f"en güvenli %50: {o['retained_mean_tvd']['50%']:.4f} (ideal {o['retained_mean_tvd_ideal']['50%']:.4f}, "
            f"hepsi {o['mean_true']:.4f})"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description="Grup bazlı model değerlendirmesi")
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--split", default="device", choices=SPLITS)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--models", default="gbm", help="virgülle: " + ", ".join(MODELS))
    p.add_argument("--twin-pairs", type=int, default=400, help="twin optimizasyonunda (devre, cihaz) çifti")
    p.add_argument("--twin-evals", type=int, default=250, help="twin optimizasyonu simülasyon bütçesi")
    p.add_argument("--twin-saturation", action="store_true", help="twin yasalarına öğrenilen yumuşak doygunluk sınırı")
    p.add_argument("--uncertainty", default=None, help="bu model için belirsizlik skoru (FR-10), ör. twin_gbm")
    p.add_argument("--alpha", type=float, default=0.1, help="üst sınırın hedef kaçırma oranı (0.1 → %%90 kapsama)")
    p.add_argument("--oracle", action="store_true", help="bilinebilir tavanı da hesapla (yavaş, Qiskit gerekir)")
    a = p.parse_args(sys.argv[1:] if argv is None else argv)

    dataset = load_dataset(a.data)
    views = build_views(dataset)
    print(f"{len(views)} run, {len(dataset.devices)} cihaz")
    models = tuple(m.strip() for m in a.models.split(",") if m.strip())
    unknown = set(models) - set(MODELS)
    if unknown:
        p.error(f"Bilinmeyen model: {sorted(unknown)}")
    oracle = None
    if a.oracle:
        from app.ml.oracle import Oracle

        oracle = Oracle(dataset.manifest, dataset.circuits_qasm)
    context = {
        "qasm": dataset.circuits_qasm,
        "calibrations": dataset.calibrations,
        "twin": {"max_pairs": a.twin_pairs, "max_evals": a.twin_evals, "saturation": a.twin_saturation},
    }
    report = evaluate(views, a.split, a.folds, a.seed, models, oracle=oracle, context=context,
                      uncertainty=a.uncertainty, alpha=a.alpha)
    report["dataset"] = {
        "path": str(a.data),
        "files": {k: v["sha256"] for k, v in dataset.manifest["files"].items()},
        "config": dataset.manifest["config"],
    }
    print(format_report(report))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    main()
