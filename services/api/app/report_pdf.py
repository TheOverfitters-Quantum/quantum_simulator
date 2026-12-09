"""PDF export of an analysis report (FR-17), with ReportLab.

Deterministic: the same report gives the same bytes (ReportLab ``invariant`` mode,
dates taken from the report). Turkish text needs a Unicode TrueType font: the first
of ``REPORT_FONT`` / DejaVu Sans (Linux, the API image) / Arial (macOS) that exists is
used; without one the built-in Helvetica is used and Turkish letters are written
without their marks (ş→s, ğ→g, ı→i), which keeps the PDF valid and readable.
"""
from __future__ import annotations

import io
import os
from functools import lru_cache
from pathlib import Path

from app.reports import KIND_LABELS, top_outcomes

FONT_CANDIDATES = [
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
]
_ASCII = str.maketrans("şŞğĞıİçÇöÖüÜâÂ≈≤≥–—", "sSgGiIcCoOuUaA~<>--")
COLORS = {"ideal": "#9aa5b1", "baseline": "#d9822b", "prediction": "#2b6cb0"}


@lru_cache(maxsize=1)
def _fonts() -> tuple[str, str, bool]:
    """(regular, bold, unicode) font names registered with ReportLab."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    candidates = list(FONT_CANDIDATES)
    if os.environ.get("REPORT_FONT"):
        regular = os.environ["REPORT_FONT"]
        candidates.insert(0, (regular, os.environ.get("REPORT_FONT_BOLD", regular)))
    for regular, bold in candidates:
        if Path(regular).is_file():
            bold = bold if Path(bold).is_file() else regular
            pdfmetrics.registerFont(TTFont("ReportSans", regular))
            pdfmetrics.registerFont(TTFont("ReportSans-Bold", bold))
            return "ReportSans", "ReportSans-Bold", True
    return "Helvetica", "Helvetica-Bold", False


def _fmt(v, digits: int = 4) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def _kit():
    """Fonts, styles and helpers shared by the job report and the comparison report."""
    from types import SimpleNamespace
    from xml.sax.saxutils import escape

    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Table, TableStyle

    regular, bold, unicode_ok = _fonts()

    def t(text) -> str:
        text = str(text)
        return text if unicode_ok else text.translate(_ASCII)

    base = ParagraphStyle("base", fontName=regular, fontSize=9, leading=12)
    small = ParagraphStyle("small", parent=base, fontSize=7.5, leading=9.5, textColor=colors.HexColor("#4a5568"))
    h1 = ParagraphStyle("h1", parent=base, fontName=bold, fontSize=16, leading=20, spaceAfter=4)
    h2 = ParagraphStyle("h2", parent=base, fontName=bold, fontSize=11, leading=14, spaceBefore=10, spaceAfter=4)
    td = ParagraphStyle("td", parent=base, fontSize=8, leading=10)
    th = ParagraphStyle("th", parent=td, fontName=bold)

    def p(text, style=base):
        return Paragraph(escape(t(text)), style)

    def table(rows, widths=None, header=True):
        data = [[p(c, th if header and r == 0 else td) for c in row] for r, row in enumerate(rows)]
        tbl = Table(data, colWidths=widths, hAlign="LEFT")
        style = [
            ("FONT", (0, 0), (-1, -1), regular, 8),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#e2e8f0")),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2), ("TOPPADDING", (0, 0), (-1, -1), 2),
        ]
        if header:
            style += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#edf2f7"))]
        tbl.setStyle(TableStyle(style))
        return tbl

    def kv(pairs):
        return table([[k, _fmt(v)] for k, v in pairs], widths=[64 * mm, 110 * mm], header=False)

    def build(story, title: str, platform: str, footer_left: str) -> bytes:
        buf = io.BytesIO()
        doc = SimpleDocTemplate(
            buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
            title=t(title), author=t(platform), creator=t(platform), invariant=1,
        )

        def footer(canvas, _doc):
            canvas.saveState()
            canvas.setFont(regular, 7)
            canvas.setFillColor(colors.HexColor("#718096"))
            canvas.drawString(18 * mm, 9 * mm, t(footer_left))
            canvas.drawRightString(A4[0] - 18 * mm, 9 * mm, t(f"Sayfa {canvas.getPageNumber()}"))
            canvas.restoreState()

        doc.build(story, onFirstPage=footer, onLaterPages=footer)
        return buf.getvalue()

    return SimpleNamespace(regular=regular, bold=bold, unicode_ok=unicode_ok, t=t, p=p, table=table, kv=kv,
                           build=build, base=base, small=small, h1=h1, h2=h2)


def render_pdf(report: dict) -> bytes:
    from reportlab.graphics.charts.barcharts import VerticalBarChart
    from reportlab.graphics.charts.legends import Legend
    from reportlab.graphics.shapes import Drawing
    from reportlab.lib import colors
    from reportlab.lib.units import mm
    from reportlab.platypus import KeepTogether, Spacer

    k_ = _kit()
    regular, t, p, table, kv = k_.regular, k_.t, k_.p, k_.table, k_.kv
    base, small, h1, h2 = k_.base, k_.small, k_.h1, k_.h2

    r = report
    device = r["device"]
    cal = device["calibration"]
    trn = r["transpilation"]
    job = r["job"]
    story = [
        p(f"Analiz Raporu — {r['report']['platform']}", h1),
        p(f"İş {r['report']['job_id']} · {device['device_id']} · {r['report']['generated_at'] or ''}", small),
        Spacer(1, 6),
    ]

    if r["summary"]:
        story.append(p("Özet", h2))
        story += [p("• " + line) for line in r["summary"]]

    # distributions: chart + table of the most likely outcomes
    tops = top_outcomes(r, k=12)
    kinds = [k for k in ("ideal", "baseline", "prediction") if k in r["distributions"]]
    if tops:
        story.append(p("Çıktı dağılımları (en olası sonuçlar)", h2))
        chart_n = min(len(tops), 8)
        long_labels = len(tops[0][0]) > 6  # rotated: leave room below the axis
        pad = 26 * mm if long_labels else 12 * mm
        d = Drawing(170 * mm, 50 * mm + pad)
        bc = VerticalBarChart()
        bc.x, bc.y, bc.width, bc.height = 12 * mm, pad, 120 * mm, 46 * mm
        bc.data = [[tops[i][1][k] for i in range(chart_n)] for k in kinds]
        bc.categoryAxis.categoryNames = [tops[i][0] for i in range(chart_n)]
        bc.categoryAxis.labels.fontName = regular
        bc.categoryAxis.labels.fontSize = 6 if long_labels else 7
        bc.categoryAxis.labels.angle = 30 if long_labels else 0
        bc.categoryAxis.labels.boxAnchor = "ne" if long_labels else "n"
        bc.valueAxis.valueMin = 0
        bc.valueAxis.labels.fontName = regular
        bc.valueAxis.labels.fontSize = 7
        for i, k in enumerate(kinds):
            bc.bars[i].fillColor = colors.HexColor(COLORS[k])
            bc.bars[i].strokeColor = None
        d.add(bc)
        legend = Legend()
        legend.x, legend.y = 138 * mm, pad + 38 * mm
        legend.fontName, legend.fontSize = regular, 7
        legend.colorNamePairs = [(colors.HexColor(COLORS[k]), t(KIND_LABELS[k])) for k in kinds]
        d.add(legend)
        story.append(d)
        rows = [["Bitstring"] + [KIND_LABELS[k] for k in kinds]]
        rows += [[bits] + [_fmt(v[k]) for k in kinds] for bits, v in tops]
        story.append(table(rows, widths=[40 * mm] + [30 * mm] * len(kinds)))
        story.append(p("Bitstring'in en sağdaki karakteri klasik bit 0'dır (Qiskit sırası).", small))

    metrics = r["metrics"]
    pairs = [("baseline_vs_ideal", "Baseline – İdeal"), ("prediction_vs_ideal", "Tahmin – İdeal"),
             ("prediction_vs_baseline", "Tahmin – Baseline")]
    rows = [["Karşılaştırma", "TVD", "JSD", "MAE", "Ağırlıklı Jaccard"]]
    rows += [[label] + [_fmt(metrics[key].get(m)) for m in ("tvd", "jsd", "mae", "weighted_jaccard")]
             for key, label in pairs if key in metrics]
    if len(rows) > 1:
        story.append(KeepTogether([p("Metrikler (FR-11)", h2), table(rows)]))

    pred = metrics.get("prediction")
    if pred:
        model = r["model"] or {}
        story.append(KeepTogether([
            p("Tahmin ve belirsizlik (FR-09, FR-10)", h2),
            kv([
                ("Model", f"{model.get('name')} v{model.get('version')} ({model.get('bundle_id')})"),
                ("Modelin CV TVD'si (leave-device-out)", model.get("cv_tvd")),
                ("Cihaz eğitimde var mı", "evet" if model.get("device_seen_in_training") else "hayır"),
                ("Beklenen hata (TVD)", pred["expected_error_tvd"]),
                (f"%{round(100 * pred['coverage_target'])} üst sınır (run düzeyi)", pred["upper_bound_tvd"]),
                (f"%{round(100 * pred['coverage_target'])} üst sınır (cihaz düzeyi)", pred["upper_bound_tvd_device"]),
                ("Güvenilirlik skoru", pred["reliability"]),
                ("Modelin baseline shot sayısı", pred.get("model_shots")),
            ]),
        ]))

    story.append(p("Devre", h2))
    feats = r["circuit"]["features"] or {}
    story.append(kv([
        ("Devre hash'i", r["circuit"]["circuit_hash"]),
        ("Qubit / klasik bit", f"{r['circuit']['num_qubits']} / {r['circuit']['num_clbits']}"),
        ("Derinlik (mantıksal)", feats.get("depth")),
        ("Kapı sayısı (1q / 2q / toplam)",
         f"{feats.get('single_qubit_gate_count')} / {feats.get('two_qubit_gate_count')} / {feats.get('gate_count_total')}"),
    ]))

    story.append(p("Cihaz, kalibrasyon ve eşleme", h2))
    med = cal["medians_used"]
    story.append(kv([
        ("Cihaz", f"{device['device_id']} ({cal['num_qubits']} qubit, {cal['source']})"),
        ("Kalibrasyon tarihi", cal["calibrated_at"]),
        ("Kalibrasyon checksum", cal["checksum"]),
        ("Transpile (seviye / seed)", f"{trn['optimization_level']} / {trn['seed_transpiler']}"),
        ("Transpile sonrası derinlik / 2q kapı", f"{trn['depth']} / {trn['two_qubit_gate_count']}"),
        ("Başlangıç eşlemesi (mantıksal → fiziksel)", trn["initial_layout"]),
        ("Kullanılan fiziksel qubitler", trn["active_qubits"]),
        ("Medyan T1 / T2 (µs)", f"{_fmt(med['t1_us'], 1)} / {_fmt(med['t2_us'], 1)}"),
        ("Medyan readout / 2q hata", f"{_fmt(med['readout_error'])} / {_fmt(med['two_qubit_error'])}"),
    ]))
    qrows = [["Qubit", "T1 (µs)", "T2 (µs)", "Readout hata", "P(0|1)", "P(1|0)"]]
    qrows += [[q["qubit"], _fmt(q["t1_us"], 1), _fmt(q["t2_us"], 1), _fmt(q["readout_error"]),
               _fmt(q["prob_meas0_prep1"]), _fmt(q["prob_meas1_prep0"])] for q in cal["used_qubits"][:24]]
    if len(qrows) > 1:
        story += [Spacer(1, 4), table(qrows)]
        if len(cal["used_qubits"]) > 24:
            story.append(p(f"… ve {len(cal['used_qubits']) - 24} qubit daha (JSON raporda tamamı var).", small))

    story.append(p("Tekrar üretim", h2))
    versions = job.get("versions") or {}
    story.append(kv([
        ("İş türleri", ", ".join(KIND_LABELS.get(k, k) for k in job["kinds"])),
        ("Shot / seed", f"{job['shots']} / {job['seed']}"),
        ("Deneme sayısı", job["attempts"]),
        ("Süre (sn)", job.get("elapsed_s")),
        ("Kütüphaneler", ", ".join(f"{k} {v}" for k, v in sorted(versions.items()))),
        ("Eşleme oturumla aynı", {True: "evet", False: "HAYIR", None: "—"}[trn.get("layout_matches_session")]),
    ] + [(f"{KIND_LABELS.get(k, k)} sha256", a["sha256"]) for k, a in r["artifacts"].items()]))
    story += [Spacer(1, 6), p(r["reference"]["note"], small)]

    return k_.build(story, f"Analiz Raporu {r['report']['job_id']}", r["report"]["platform"],
                    f"{r['report']['platform']} · rapor biçimi {r['report']['format_version']}")
