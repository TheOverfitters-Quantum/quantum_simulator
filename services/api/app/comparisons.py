"""Device comparison (KD-13): which device is the circuit predicted to suffer least on?

The ranking uses the model's prediction of the output distribution: ``predicted_tvd``
is the TVD between the predicted distribution and the ideal one. ``baseline_tvd`` is
the same number from the device's reported calibration alone (Qiskit Aer); where the
two rankings disagree, the model has seen something the reported calibration does not
show, which is what the digital twin is for.

A ranking is only as good as the predictions: two devices whose predicted TVDs differ by
less than the sum of their expected prediction errors are reported as not
distinguishable from each other rather than ordered.
"""
from __future__ import annotations

from typing import Optional

from sqlalchemy.orm import Session

from app import models
from app.reports import PLATFORM, domain_reasons

COMPARISON_FORMAT_VERSION = "1"
PENDING = ("queued", "running")
STATUS_LABELS = {"queued": "kuyrukta", "running": "çalışıyor", "succeeded": "tamamlandı", "failed": "başarısız"}


def _iso(dt) -> Optional[str]:
    return dt.isoformat() if dt else None


def status_of(jobs: list[models.SimulationJob]) -> str:
    statuses = [j.status for j in jobs]
    if any(s in PENDING for s in statuses):
        return "running" if any(s != "queued" for s in statuses) else "queued"
    if all(s == "succeeded" for s in statuses):
        return "succeeded"
    return "partial" if any(s == "succeeded" for s in statuses) else "failed"


def _device_row(job: models.SimulationJob, num_qubits: dict[str, int], training_devices: set[str]) -> dict:
    session = job.analysis_session
    trn = session.transpilation
    metrics = job.metrics or {}
    pred = metrics.get("prediction") or {}
    row = {
        "device_id": session.device_id,
        "num_qubits": num_qubits.get(session.device_id),
        "job_id": job.id,
        "analysis_session_id": session.id,
        "status": job.status,
        "error_code": job.error_code,
        "device_seen_in_training": session.device_id in training_devices,
        "transpiled": {
            "depth": trn.depth if trn else None,
            "two_qubit_gate_count": trn.two_qubit_gate_count if trn else None,
            "active_qubits": len(trn.active_qubits or []) if trn else None,
        },
        "predicted_tvd": (metrics.get("prediction_vs_ideal") or {}).get("tvd"),
        "baseline_tvd": (metrics.get("baseline_vs_ideal") or {}).get("tvd"),
        "expected_error_tvd": pred.get("expected_error_tvd"),
        "upper_bound_tvd": pred.get("upper_bound_tvd"),
        "reliability": pred.get("reliability"),
        "domain": pred.get("domain"),  # KD-16; None for jobs predicted before the guard
        "rank": None,
        "baseline_rank": None,
        "distinguishable_from_best": None,
    }
    return row


def _rank(rows: list[dict]) -> list[dict]:
    """Order finished devices by predicted TVD (ties: device id) and mark which of
    them cannot be told apart from the best one."""
    done = [r for r in rows if r["status"] == "succeeded" and r["predicted_tvd"] is not None]
    done.sort(key=lambda r: (r["predicted_tvd"], r["device_id"]))
    for i, r in enumerate(done, start=1):
        r["rank"] = i
    by_baseline = sorted((r for r in done if r["baseline_tvd"] is not None),
                         key=lambda r: (r["baseline_tvd"], r["device_id"]))
    for i, r in enumerate(by_baseline, start=1):
        r["baseline_rank"] = i
    if done:
        best = done[0]
        best["distinguishable_from_best"] = False
        for r in done[1:]:
            margin = (best["expected_error_tvd"] or 0.0) + (r["expected_error_tvd"] or 0.0)
            r["distinguishable_from_best"] = (r["predicted_tvd"] - best["predicted_tvd"]) > margin
    return done


def _summary(status: str, ranked: list[dict], rows: list[dict], excluded: list[dict]) -> list[str]:
    lines: list[str] = []
    if status in PENDING:
        finished = sum(1 for r in rows if r["status"] not in PENDING)
        return [f"Karşılaştırma sürüyor: {finished}/{len(rows)} cihaz bitti."]
    if ranked:
        # sentences are built so that no Turkish suffix is attached to a device name
        best = ranked[0]
        lines.append(
            f"En az bozulma beklenen cihaz: {best['device_id']}. Tahmini çıktı idealden TVD = "
            f"{best['predicted_tvd']:.3f} uzakta (tahminin beklenen hatası ≈ {best['expected_error_tvd']:.3f})."
        )
        ties = [r["device_id"] for r in ranked[1:] if not r["distinguishable_from_best"]]
        if ties:
            lines.append(
                f"Şu cihazlarla birinci sıradaki arasındaki fark, tahminlerin beklenen hatasından küçük: "
                f"{', '.join(ties)}. Bu cihazlar arasında güvenilir bir sıralama yapılamıyor."
            )
        elif len(ranked) > 1:
            lines.append("Birinci sıradaki cihaz, diğerlerinden tahmin belirsizliğinin ötesinde daha iyi.")
        base_best = next((r for r in ranked if r["baseline_rank"] == 1), None)
        if base_best and base_best["device_id"] != best["device_id"]:
            if base_best["distinguishable_from_best"]:
                lines.append(
                    f"Yalnızca cihazların bildirdiği kalibrasyona bakılsaydı (baseline) en iyi cihaz "
                    f"{base_best['device_id']} görünürdü; modelin tahmininde bu cihaz birinciden belirgin biçimde "
                    "kötü. Model, bildirilen kalibrasyonda görünmeyen sapmaları hesaba katıyor."
                )
            else:
                lines.append(
                    f"Bildirilen kalibrasyona göre (baseline) en iyi görünen cihaz {base_best['device_id']}; "
                    "modelin tahmininde bu cihaz birinciden ayırt edilemiyor."
                )
        outside = [r for r in ranked if domain_reasons(r["domain"])]
        if outside:
            lines.append(
                f"{len(outside)}/{len(ranked)} cihazda tahmin modelin eğitim alanının dışında: "
                + "; ".join(f"{r['device_id']} ({', '.join(domain_reasons(r['domain']))})" for r in outside)
                + ". Bu cihazlarda yalnızca öğrenilmiş gürültü modeli (twin) kullanıldı (KD-16)."
            )
        unseen = [r["device_id"] for r in ranked
                  if not r["device_seen_in_training"] and not domain_reasons(r["domain"])]
        if unseen:
            lines.append(
                f"{len(unseen)}/{len(ranked)} cihaz modelin eğitim verisinde yok ({', '.join(unseen)}); "
                "modelin ana değerlendirmesi zaten görülmemiş cihazlarda yapıldı, ama bu cihazlar için "
                "belirsizlik daha yüksek olabilir."
            )
    failed = [r for r in rows if r["status"] == "failed"]
    if failed:
        lines.append("İş başarısız oldu: " + ", ".join(f"{r['device_id']} ({r['error_code']})" for r in failed) + ".")
    for e in excluded:
        lines.append(f"{e['device_id']} devreyi çalıştıramıyor: {e['message']}")
    return lines


def build_view(db: Session, comparison: models.Comparison) -> dict:
    from quant_core.calibration import list_devices

    num_qubits = {d["device_id"]: d["num_qubits"] for d in list_devices()}
    mv = db.get(models.ModelVersion, comparison.model_version_id)
    training_devices = set((mv.training or {}).get("devices") or []) if mv else set()
    jobs = list(comparison.jobs)
    rows = [_device_row(j, num_qubits, training_devices) for j in jobs]
    ranked = _rank(rows)
    rows.sort(key=lambda r: (r["rank"] is None, r["rank"] or 0, comparison.device_ids.index(r["device_id"])))
    excluded = [{"device_id": d, "num_qubits": num_qubits.get(d), **reason}
                for d, reason in (comparison.excluded or {}).items()]
    status = status_of(jobs)
    circuit = comparison.circuit
    features = circuit.features
    finished = [j.finished_at for j in jobs if j.finished_at]
    return {
        "id": comparison.id,
        "format_version": COMPARISON_FORMAT_VERSION,
        "platform": PLATFORM,
        "status": status,
        "created_at": _iso(comparison.created_at),
        "finished_at": _iso(max(finished)) if finished and status not in PENDING else None,
        "progress": {"total": len(jobs), "finished": sum(1 for j in jobs if j.status not in PENDING)},
        "summary": _summary(status, ranked, rows, excluded),
        "circuit": {
            "circuit_hash": circuit.circuit_hash,
            "num_qubits": circuit.num_qubits,
            "depth": features.depth if features else None,
            "two_qubit_gate_count": features.two_qubit_gate_count if features else None,
        },
        "shots": comparison.shots,
        "seed": comparison.seed,
        "model": {
            "id": comparison.model_version_id,
            "name": mv.name if mv else None,
            "version": mv.version if mv else None,
            "cv_tvd": (mv.metrics or {}).get("cv_tvd") if mv else None,
        },
        "ranking": [r["device_id"] for r in ranked],
        "devices": rows,
        "excluded": excluded,
    }


def render_pdf(view: dict) -> bytes:
    """One page: summary, ranking chart (predicted vs baseline TVD) and the table."""
    from reportlab.graphics.charts.barcharts import HorizontalBarChart
    from reportlab.graphics.charts.legends import Legend
    from reportlab.graphics.shapes import Drawing
    from reportlab.lib import colors
    from reportlab.lib.units import mm
    from reportlab.platypus import Spacer

    from app.report_pdf import COLORS, _fmt, _kit

    k = _kit()
    p, table, kv = k.p, k.table, k.kv
    story = [
        p(f"Cihaz Karşılaştırması — {view['platform']}", k.h1),
        p(f"Karşılaştırma {view['id']} · {len(view['devices'])} cihaz · "
          f"{(view['finished_at'] or view['created_at'] or '')[:19].replace('T', ' ')} UTC", k.small),
        Spacer(1, 6),
    ]
    if view["summary"]:
        story.append(p("Özet", k.h2))
        story += [p("• " + line) for line in view["summary"]]

    ranked = [r for r in view["devices"] if r["rank"] is not None]
    if ranked:
        story.append(p("İdealden uzaklık (TVD, küçük olan iyi)", k.h2))
        n = len(ranked)
        row_h = 7 * mm
        d = Drawing(170 * mm, n * row_h + 16 * mm)
        bc = HorizontalBarChart()
        bc.x, bc.y, bc.width, bc.height = 34 * mm, 8 * mm, 100 * mm, n * row_h
        # drawn bottom-up: reverse so that rank 1 is on top
        bc.data = [[r["predicted_tvd"] for r in reversed(ranked)],
                   [r["baseline_tvd"] or 0.0 for r in reversed(ranked)]]
        bc.categoryAxis.categoryNames = [k.t(r["device_id"]) for r in reversed(ranked)]
        bc.categoryAxis.labels.fontName = k.regular
        bc.categoryAxis.labels.fontSize = 7
        bc.valueAxis.valueMin = 0
        bc.valueAxis.labels.fontName = k.regular
        bc.valueAxis.labels.fontSize = 7
        for i, kind in enumerate(("prediction", "baseline")):
            bc.bars[i].fillColor = colors.HexColor(COLORS[kind])
            bc.bars[i].strokeColor = None
        d.add(bc)
        legend = Legend()
        legend.x, legend.y = 138 * mm, 8 * mm + n * row_h
        legend.fontName, legend.fontSize = k.regular, 7
        legend.colorNamePairs = [(colors.HexColor(COLORS["prediction"]), k.t("Tahmin")),
                                 (colors.HexColor(COLORS["baseline"]), k.t("Baseline"))]
        d.add(legend)
        story.append(d)

    story.append(p("Sıralama", k.h2))
    rows = [["#", "Cihaz", "Qubit", "Derinlik / 2q", "Tahmin TVD", "Beklenen hata", "%90 sınır",
             "Baseline TVD", "Eğitimde", "Durum"]]
    for r in view["devices"]:
        rank = str(r["rank"]) if r["rank"] else "—"
        if r["rank"] and r["rank"] > 1 and not r["distinguishable_from_best"]:
            rank += " ≈"
        rows.append([
            rank, r["device_id"], _fmt(r["num_qubits"]),
            f"{_fmt(r['transpiled']['depth'])} / {_fmt(r['transpiled']['two_qubit_gate_count'])}",
            _fmt(r["predicted_tvd"]), _fmt(r["expected_error_tvd"]), _fmt(r["upper_bound_tvd"]),
            _fmt(r["baseline_tvd"]),
            "alan dışı" if domain_reasons(r["domain"]) else ("evet" if r["device_seen_in_training"] else "hayır"),
            STATUS_LABELS.get(r["status"], r["status"]) + (f" ({r['error_code']})" if r["error_code"] else ""),
        ])
    table_widths = [9 * mm, 26 * mm, 12 * mm, 19 * mm, 17 * mm, 17 * mm, 15 * mm, 17 * mm, 17 * mm, 21 * mm]
    story.append(table(rows, widths=table_widths))
    story.append(p("≈: birinci cihazdan farkı tahminlerin beklenen hatasından küçük (ayırt edilemiyor).", k.small))
    if view["excluded"]:
        story.append(p("Devreyi çalıştıramayan cihazlar", k.h2))
        story.append(table([["Cihaz", "Qubit", "Neden"]] +
                           [[e["device_id"], _fmt(e["num_qubits"]), e["message"]] for e in view["excluded"]],
                           widths=[30 * mm, 14 * mm, 130 * mm]))
    story.append(p("Ayarlar", k.h2))
    m = view["model"]
    story.append(kv([
        ("Devre hash", view["circuit"]["circuit_hash"]),
        ("Mantıksal qubit / derinlik / 2q kapı",
         f"{view['circuit']['num_qubits']} / {view['circuit']['depth']} / {view['circuit']['two_qubit_gate_count']}"),
        ("Shot / seed (bütün cihazlarda aynı)", f"{view['shots']} / {view['seed']}"),
        ("Model", f"{m['name']} v{m['version']} (CV TVD {_fmt(m['cv_tvd'])})"),
    ]))
    return k.build(story, f"Cihaz Karşılaştırması {view['id']}", view["platform"],
                   f"{view['platform']} · karşılaştırma biçimi {view['format_version']}")
