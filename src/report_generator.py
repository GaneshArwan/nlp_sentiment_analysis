"""Publication-grade PDF evaluation report generator for NLP sentiment models."""

from html import escape
import json
import math
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    KeepTogether,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
import seaborn as sns

# Palette
NAVY = colors.HexColor("#1B365D")
ACCENT_BLUE = colors.HexColor("#2B6CB0")
SLATE = colors.HexColor("#4A5568")
MUTED = colors.HexColor("#718096")
LIGHT_BG = colors.HexColor("#F4F6F9")
ALT_ROW = colors.HexColor("#F8FAFC")
BORDER = colors.HexColor("#CBD5E0")
DARK_TEXT = colors.HexColor("#1A202C")


def _is_valid_number(val: Any) -> bool:
    """Return True if val is a finite int/float (excluding bool)."""
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def calc_accuracy_ci(p: float, n: int) -> float:
    """Calculate 95% confidence interval half-width for a binomial proportion."""
    if not _is_valid_number(p):
        return 0.0
    p_clamped = min(max(float(p), 0.0), 1.0)
    n_safe = max(int(n), 1)
    return float(1.96 * np.sqrt((p_clamped * (1.0 - p_clamped)) / n_safe))


def approx_composite_ci(p: float, n: int) -> float:
    """
    Approximate 95% CI half-width for composite metrics (Precision, Recall, F1).

    Uses a conservative variance inflation factor (VIF = 1.5) on binomial
    variance because paired per-sample predictions are not persisted.
    """
    if not _is_valid_number(p):
        return 0.0
    p_clamped = min(max(float(p), 0.0), 1.0)
    n_safe = max(int(n), 1)
    vif = 1.5
    return float(1.96 * np.sqrt(vif * (p_clamped * (1.0 - p_clamped)) / n_safe))


def get_ci_for_metric(metric_name: str, score: float, n_test: int) -> float:
    """Dispatch exact binomial CI for Accuracy and VIF-inflated CI otherwise."""
    if metric_name == "Accuracy":
        return calc_accuracy_ci(score, n_test)
    return approx_composite_ci(score, n_test)


def calc_two_proportion_ztest(p1: float, p2: float, n1: int, n2: int) -> Tuple[float, float]:
    """
    Compute an independent two-proportion z-statistic and two-sided p-value.

    Used as a large-sample approximation when paired predictions (for McNemar's
    test) are unavailable in summary JSON artifacts.
    """
    if not (_is_valid_number(p1) and _is_valid_number(p2)):
        return 0.0, 1.0
    p1_c = min(max(float(p1), 0.0), 1.0)
    p2_c = min(max(float(p2), 0.0), 1.0)
    n1_safe = max(int(n1), 1)
    n2_safe = max(int(n2), 1)

    p_pool = (p1_c * n1_safe + p2_c * n2_safe) / (n1_safe + n2_safe)
    se = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n1_safe + 1.0 / n2_safe))
    if se == 0.0:
        return 0.0, 1.0
    z_stat = (p1_c - p2_c) / se
    p_val = math.erfc(abs(z_stat) / math.sqrt(2.0))
    return float(z_stat), float(p_val)


def load_and_validate_metrics(filepath: str) -> Dict[str, Any]:
    """Load a JSON object artifact from disk and validate its root type."""
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object in {filepath}")
        return data
    except (FileNotFoundError, json.JSONDecodeError) as e:
        raise ValueError(f"Error loading {filepath}: {str(e)}")


def _has_per_class_metrics(baseline_metrics: Dict[str, Any]) -> bool:
    """Return True when lr_report and nb_report contain per-class P/R/F1."""
    required_keys = {"precision", "recall", "f1-score", "support"}
    for report_key in ("lr_report", "nb_report"):
        report = baseline_metrics.get(report_key, {})
        for cls_key in ("0", "1"):
            cls_metrics = report.get(cls_key, {})
            if not isinstance(cls_metrics, dict) or not required_keys.issubset(cls_metrics.keys()):
                return False
            if not all(_is_valid_number(cls_metrics[k]) for k in required_keys):
                return False
    return True


def generate_charts(
    baseline_metrics: Dict[str, Any],
    transformer_metrics: Dict[str, Any],
    n_test: int,
    stats: Optional[Dict[str, Any]] = None,
) -> None:
    """Generate Fig. 1 (overall model comparison) and Fig. 2 (per-class baselines)."""
    lr_acc = float(baseline_metrics["lr_accuracy"])
    lr_p = float(baseline_metrics["lr_report"]["macro avg"]["precision"])
    lr_r = float(baseline_metrics["lr_report"]["macro avg"]["recall"])
    lr_f1 = float(baseline_metrics["lr_report"]["macro avg"]["f1-score"])

    nb_acc = float(baseline_metrics["nb_accuracy"])
    nb_p = float(baseline_metrics["nb_report"]["macro avg"]["precision"])
    nb_r = float(baseline_metrics["nb_report"]["macro avg"]["recall"])
    nb_f1 = float(baseline_metrics["nb_report"]["macro avg"]["f1-score"])

    t_acc = float(transformer_metrics["eval_accuracy"])
    t_p = float(transformer_metrics["eval_precision"])
    t_r = float(transformer_metrics["eval_recall"])
    t_f1 = float(transformer_metrics["eval_f1"])

    rows = []
    models = ["TF-IDF + LR", "Multinomial NB", "DistilBERT"]
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
    all_scores = [lr_acc, lr_p, lr_r, lr_f1, nb_acc, nb_p, nb_r, nb_f1, t_acc, t_p, t_r, t_f1]

    for model, model_key, scores in zip(
        models,
        ("lr", "nb", "distilbert"),
        [[lr_acc, lr_p, lr_r, lr_f1], [nb_acc, nb_p, nb_r, nb_f1], [t_acc, t_p, t_r, t_f1]],
    ):
        for metric, metric_key, score in zip(metrics, ("accuracy", "macro_precision", "macro_recall", "macro_f1"), scores):
            entry = _stat_entry(stats, model_key, metric_key)
            if entry:
                low, high = float(entry["ci"][0]), float(entry["ci"][1])
            else:
                half = get_ci_for_metric(metric, score, n_test)
                low, high = max(score - half, 0.0), min(score + half, 1.0)
            rows.append({"Model": model, "Metric": metric, "Score": score, "Low": low, "High": high})

    df = pd.DataFrame(rows)

    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    x = np.arange(len(models))
    width = 0.19
    palette = sns.color_palette("colorblind", len(metrics))

    for i, metric in enumerate(metrics):
        sub = df[df["Metric"] == metric]
        scores_arr = [float(sub[sub["Model"] == m]["Score"].iloc[0]) for m in models]
        low_arr = [float(sub[sub["Model"] == m]["Low"].iloc[0]) for m in models]
        high_arr = [float(sub[sub["Model"] == m]["High"].iloc[0]) for m in models]
        err_lo = [max(s - lo, 0.0) for s, lo in zip(scores_arr, low_arr)]
        err_hi = [max(hi - s, 0.0) for s, hi in zip(scores_arr, high_arr)]
        offset = (i - 1.5) * width
        bars = ax.bar(
            x + offset,
            scores_arr,
            width,
            label=metric,
            yerr=[err_lo, err_hi],
            capsize=3,
            color=palette[i],
            edgecolor="#2D3748",
            linewidth=0.5,
            error_kw={"elinewidth": 1.0, "ecolor": "#2D3748"},
        )
        for bar, score, err in zip(bars, scores_arr, err_hi):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                min(score + err + 0.012, 1.03),
                f"{score:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#1A202C",
            )

    min_score = min(all_scores)
    y_min = 0.50 if min_score >= 0.60 else 0.0
    ax.set_ylim(y_min, 1.08)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9.5, fontweight="bold", color="#1A202C")
    ax.set_ylabel("Score (Macro-Averaged)", fontsize=9.5, color="#1A202C")
    ax.set_title(
        f"Model Evaluation Comparison on Test Split (N={n_test}, 95% CI Error Bars)",
        fontsize=10.5,
        fontweight="bold",
        color="#1B365D",
        pad=26,
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.13),
        ncol=4,
        frameon=False,
        fontsize=8.5,
    )
    ax.yaxis.grid(True, linestyle="--", alpha=0.45)
    ax.xaxis.grid(False)
    sns.despine(ax=ax)
    plt.tight_layout()
    plt.savefig("accuracy_chart.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    if _has_per_class_metrics(baseline_metrics):
        _generate_per_class_chart(baseline_metrics)


def _generate_per_class_chart(baseline_metrics: Dict[str, Any]) -> None:
    """Generate Fig. 2 showing per-class Precision, Recall, and F1 for baselines."""
    lr0 = baseline_metrics["lr_report"]["0"]
    lr1 = baseline_metrics["lr_report"]["1"]
    nb0 = baseline_metrics["nb_report"]["0"]
    nb1 = baseline_metrics["nb_report"]["1"]

    categories = [
        f"TF-IDF+LR\nNeg (n={int(lr0['support'])})",
        f"TF-IDF+LR\nPos (n={int(lr1['support'])})",
        f"Multinomial NB\nNeg (n={int(nb0['support'])})",
        f"Multinomial NB\nPos (n={int(nb1['support'])})",
    ]
    cls_dicts = [lr0, lr1, nb0, nb1]
    metric_keys = [("precision", "Precision"), ("recall", "Recall"), ("f1-score", "F1-Score")]

    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    x = np.arange(len(categories))
    width = 0.24
    palette = sns.color_palette("colorblind", len(metric_keys))

    for i, (m_key, m_label) in enumerate(metric_keys):
        vals = [float(d[m_key]) for d in cls_dicts]
        bars = ax.bar(
            x + (i - 1.0) * width,
            vals,
            width,
            label=m_label,
            color=palette[i],
            edgecolor="#2D3748",
            linewidth=0.5,
        )
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.01,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#1A202C",
            )

    min_cls_score = min(
        float(d[m_key]) for d in cls_dicts for m_key, _ in metric_keys
    )
    ax.set_ylim(0.50 if min_cls_score >= 0.60 else 0.0, 1.02)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=8.8, fontweight="bold", color="#1A202C")
    ax.set_ylabel("Class Score", fontsize=9.5, color="#1A202C")
    ax.set_title(
        "Heuristic Baseline Class-Level Precision, Recall, and F1 Breakdown",
        fontsize=10.5,
        fontweight="bold",
        color="#1B365D",
        pad=24,
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.13),
        ncol=3,
        frameon=False,
        fontsize=8.5,
    )
    ax.yaxis.grid(True, linestyle="--", alpha=0.45)
    ax.xaxis.grid(False)
    sns.despine(ax=ax)
    plt.tight_layout()
    plt.savefig("class_metrics_chart.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _draw_page_chrome(canvas: Canvas, doc: BaseDocTemplate) -> None:
    """Render running header and footer with page numbers."""
    canvas.saveState()
    width, height = letter
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.6)
    canvas.line(doc.leftMargin, height - 0.48 * inch, width - doc.rightMargin, height - 0.48 * inch)
    canvas.line(doc.leftMargin, 0.48 * inch, width - doc.rightMargin, 0.48 * inch)

    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    if doc.page > 1:
        canvas.drawString(doc.leftMargin, height - 0.38 * inch, "Review sentiment benchmark: model evaluation report")
        canvas.drawRightString(width - doc.rightMargin, height - 0.38 * inch, "Dataset: fancyzhx/amazon_polarity")

    canvas.drawString(doc.leftMargin, 0.32 * inch, "All figures are read from the JSON evaluation artifacts")
    canvas.drawRightString(width - doc.rightMargin, 0.32 * inch, f"Page {doc.page}")
    canvas.restoreState()


def _format_pvalue(p_val: float) -> str:
    """Format a p-value without claiming p = 0.0000 (markup-safe for Paragraph)."""
    if p_val < 0.0001:
        return "p &lt; 0.0001"
    return f"p = {p_val:.4f}"


ROMAN = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
MODEL_KEYS = {"lr": "TF-IDF + LR", "nb": "Multinomial NB", "distilbert": "DistilBERT"}


def _load_optional_stats(path: str = "evaluation_stats.json") -> Optional[Dict[str, Any]]:
    """Load evaluation_stats.json when present and well formed, else None."""
    try:
        data = load_and_validate_metrics(path)
    except ValueError:
        return None
    models = data.get("models")
    return data if isinstance(models, dict) and models else None


def _stat_entry(stats: Optional[Dict[str, Any]], key: str, metric: str) -> Optional[Dict[str, Any]]:
    entry = (stats or {}).get("models", {}).get(key, {}).get(metric)
    if isinstance(entry, dict) and isinstance(entry.get("ci"), list) and len(entry["ci"]) == 2:
        return entry
    return None


def _interval(stats: Optional[Dict[str, Any]], key: str, metric: str, value: float, n_test: int, composite: bool) -> str:
    """Format 'value [lo, hi]' from bootstrap stats, or 'value +/- half' from the approximation."""
    entry = _stat_entry(stats, key, metric)
    if entry:
        return f"{value:.3f} [{entry['ci'][0]:.3f}, {entry['ci'][1]:.3f}]"
    half = approx_composite_ci(value, n_test) if composite else calc_accuracy_ci(value, n_test)
    return f"{value:.3f} &plusmn; {half:.3f}"


def _find_pair(stats: Optional[Dict[str, Any]], a: str, b: str) -> Optional[Dict[str, Any]]:
    for pair in (stats or {}).get("pairwise", []):
        if pair.get("a") == a and pair.get("b") == b:
            return pair
    return None


def build_pdf_report() -> None:
    """Validate JSON artifacts, render charts, and build report.pdf."""
    print("Generating model evaluation report...")

    try:
        baseline_metrics = load_and_validate_metrics("baseline_metrics.json")
        lda_topics_raw = load_and_validate_metrics("lda_topics.json")
        lda_topics: Dict[int, str] = {}
        for idx, (k, v) in enumerate(lda_topics_raw.items()):
            try:
                topic_key = int(k)
            except (TypeError, ValueError):
                topic_key = idx
            lda_topics[topic_key] = str(v)
        transformer_metrics = load_and_validate_metrics("transformer_metrics.json")

        raw_n_test = baseline_metrics.get(
            "n_test_samples",
            baseline_metrics.get("lr_report", {}).get("macro avg", {}).get("support", 400),
        )
        if not _is_valid_number(raw_n_test) or int(raw_n_test) <= 0:
            raise ValueError(
                f"Critical Data Error: n_test_samples ({raw_n_test}) must be a positive finite integer."
            )
        n_test = int(raw_n_test)

        neg_support = float(baseline_metrics.get("lr_report", {}).get("0", {}).get("support", 0))
        pos_support = float(baseline_metrics.get("lr_report", {}).get("1", {}).get("support", 0))
        total_support = neg_support + pos_support
        if total_support > 0:
            neg_pct = (neg_support / total_support) * 100.0
            pos_pct = (pos_support / total_support) * 100.0
        else:
            neg_pct = 50.0
            pos_pct = 50.0

        lr_acc = baseline_metrics["lr_accuracy"]
        lr_p = baseline_metrics["lr_report"]["macro avg"]["precision"]
        lr_r = baseline_metrics["lr_report"]["macro avg"]["recall"]
        lr_f1 = baseline_metrics["lr_report"]["macro avg"]["f1-score"]

        nb_acc = baseline_metrics["nb_accuracy"]
        nb_p = baseline_metrics["nb_report"]["macro avg"]["precision"]
        nb_r = baseline_metrics["nb_report"]["macro avg"]["recall"]
        nb_f1 = baseline_metrics["nb_report"]["macro avg"]["f1-score"]

        t_acc = transformer_metrics["eval_accuracy"]
        t_p = transformer_metrics["eval_precision"]
        t_r = transformer_metrics["eval_recall"]
        t_f1 = transformer_metrics["eval_f1"]

        metrics_to_validate = [lr_acc, lr_p, lr_r, lr_f1, nb_acc, nb_p, nb_r, nb_f1, t_acc, t_p, t_r, t_f1]
        for val in metrics_to_validate:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise TypeError(f"Critical Data Error: Metric {val} is not a numeric type.")
            if not math.isfinite(float(val)) or not (0.0 <= float(val) <= 1.0):
                raise ValueError(f"Critical Data Error: Metric {val} is outside valid 0.0 - 1.0 bounds.")

        lr_acc_f, lr_p_f, lr_r_f, lr_f1_f = float(lr_acc), float(lr_p), float(lr_r), float(lr_f1)
        nb_acc_f, nb_p_f, nb_r_f, nb_f1_f = float(nb_acc), float(nb_p), float(nb_r), float(nb_f1)
        t_acc_f, t_p_f, t_r_f, t_f1_f = float(t_acc), float(t_p), float(t_r), float(t_f1)
    except KeyError as e:
        raise KeyError(f"Missing expected key in JSON metrics: {str(e)}")

    stats = _load_optional_stats()
    if stats is not None and stats.get("n_test") != n_test:
        print(f"evaluation_stats.json covers {stats.get('n_test')} reviews, not {n_test}; ignoring it.")
        stats = None

    generate_charts(baseline_metrics, transformer_metrics, n_test, stats)
    has_per_class = _has_per_class_metrics(baseline_metrics)

    # Strongest baseline by macro F1 anchors every comparison in the text.
    base_key = "lr" if lr_f1_f >= nb_f1_f else "nb"
    base_label = MODEL_KEYS[base_key]
    base_acc_f = lr_acc_f if base_key == "lr" else nb_acc_f
    base_f1_f = lr_f1_f if base_key == "lr" else nb_f1_f
    f1_lift_pp = (t_f1_f - base_f1_f) * 100.0
    err_red = ((1.0 - base_acc_f) - (1.0 - t_acc_f)) / (1.0 - base_acc_f) * 100.0 if base_acc_f < 1.0 else 0.0

    pair_base = _find_pair(stats, "distilbert", base_key)
    if pair_base:
        p_val = float(pair_base["mcnemar"]["p_value"])
        gap = pair_base["accuracy_diff"]
        sig_text = (
            f"paired McNemar test {_format_pvalue(p_val)}; accuracy gap {gap['value'] * 100:+.2f} pp, "
            f"95% CI {gap['ci'][0] * 100:+.2f} to {gap['ci'][1] * 100:+.2f}"
        )
        sig_short = f"McNemar {_format_pvalue(p_val)}"
    else:
        z_base, p_val = calc_two_proportion_ztest(t_acc_f, base_acc_f, n_test, n_test)
        sig_text = f"independent two-proportion z = {z_base:.2f}, {_format_pvalue(p_val)}"
        sig_short = f"z={z_base:.2f}, {_format_pvalue(p_val)}"
    verdict = "outperformed" if p_val < 0.05 and t_acc_f > base_acc_f else "did not clearly outperform"
    interval_desc = (
        f"percentile bootstrap intervals from {stats.get('n_bootstrap', 0):,} paired resamples of the test reviews"
        if stats else "approximations (binomial for accuracy, variance inflation factor 1.5 for the other metrics)"
    )

    eval_loss = transformer_metrics.get("eval_loss")
    eval_runtime = transformer_metrics.get("eval_runtime")
    eval_sps = transformer_metrics.get("eval_samples_per_second")
    eval_epoch = transformer_metrics.get("epoch")
    n_train = transformer_metrics.get("n_train")
    n_val = transformer_metrics.get("n_validation")
    epochs_txt = str(int(eval_epoch)) if _is_valid_number(eval_epoch) else "n/a"

    table_keys = ["setup", "perf"] + (["pair", "rel"] if stats else []) + (["cls"] if has_per_class else []) + ["lda"]
    tl = {key: f"Table {ROMAN[i + 1]}" for i, key in enumerate(table_keys)}

    margin = 0.60 * inch
    doc = BaseDocTemplate(
        "report.pdf",
        pagesize=letter,
        rightMargin=margin,
        leftMargin=margin,
        topMargin=0.62 * inch,
        bottomMargin=0.60 * inch,
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="main")
    doc.addPageTemplates([PageTemplate(id="Report", frames=[frame], onPage=_draw_page_chrome)])
    usable_width = doc.width

    s_title = ParagraphStyle("RepTitle", fontName="Helvetica-Bold", fontSize=17.5, leading=21, textColor=NAVY, spaceAfter=3)
    s_subtitle = ParagraphStyle("RepSub", fontName="Helvetica", fontSize=10, leading=13, textColor=SLATE, spaceAfter=6)
    s_meta = ParagraphStyle("RepMeta", fontName="Helvetica", fontSize=8.3, leading=11, textColor=MUTED, spaceAfter=10)
    s_h1 = ParagraphStyle("RepH1", fontName="Helvetica-Bold", fontSize=11.5, leading=14, textColor=NAVY, spaceBefore=7, spaceAfter=3)
    s_h2 = ParagraphStyle("RepH2", fontName="Helvetica-Bold", fontSize=9.8, leading=12.5, textColor=ACCENT_BLUE, spaceBefore=5, spaceAfter=2.5)
    s_body = ParagraphStyle("RepBody", fontName="Helvetica", fontSize=9.2, leading=12.6, textColor=DARK_TEXT, alignment=TA_JUSTIFY, spaceAfter=4)
    s_bullet = ParagraphStyle("RepBullet", fontName="Helvetica", fontSize=8.9, leading=11.8, textColor=DARK_TEXT, leftIndent=12, firstLineIndent=-8, spaceAfter=1.5)
    s_caption = ParagraphStyle("RepCaption", fontName="Helvetica-Oblique", fontSize=8.1, leading=10, textColor=SLATE, alignment=TA_CENTER, spaceBefore=2, spaceAfter=5)
    s_cell = ParagraphStyle("RepCell", fontName="Helvetica", fontSize=8.3, leading=10.5, textColor=DARK_TEXT)
    s_cell_hdr = ParagraphStyle("RepCellHdr", fontName="Helvetica-Bold", fontSize=8.3, leading=10.5, textColor=colors.white)
    s_kpi_lbl = ParagraphStyle("KpiLbl", fontName="Helvetica-Bold", fontSize=7.5, leading=10, textColor=SLATE, alignment=TA_CENTER)
    s_kpi_val = ParagraphStyle("KpiVal", fontName="Helvetica-Bold", fontSize=13, leading=16, textColor=NAVY, alignment=TA_CENTER)
    s_kpi_sub = ParagraphStyle("KpiSub", fontName="Helvetica", fontSize=7.5, leading=10, textColor=MUTED, alignment=TA_CENTER)
    s_ref = ParagraphStyle("RepRef", fontName="Helvetica", fontSize=8.2, leading=11, textColor=SLATE, spaceAfter=2.5)

    def make_table(rows: List[List[Any]], col_widths: List[float], bold_last: bool = False, center_from: int = 1) -> Table:
        table = Table(rows, colWidths=col_widths)
        style = [
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ALT_ROW]),
            ("BOX", (0, 0), (-1, -1), 0.75, BORDER),
            ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ALIGN", (center_from, 1), (-1, -1), "CENTER"),
        ]
        if bold_last:
            style.append(("BACKGROUND", (0, len(rows) - 1), (-1, len(rows) - 1), colors.HexColor("#EBF4FF")))
        table.setStyle(TableStyle(style))
        return table

    def cell(text: str, bold: bool = False) -> Paragraph:
        return Paragraph(f"<b>{text}</b>" if bold else text, s_cell)

    def hdr(text: str) -> Paragraph:
        return Paragraph(text, s_cell_hdr)

    story: List[Any] = []

    story.append(Paragraph("Review Sentiment Benchmark and Complaint Topics", s_title))
    story.append(Paragraph("TF-IDF baselines compared with fine-tuned DistilBERT on Amazon product reviews, with LDA topics from negative reviews", s_subtitle))
    story.append(
        Paragraph(
            f"<b>Repository:</b> GaneshArwan/nlp_sentiment_analysis &nbsp;|&nbsp; "
            f"<b>Dataset:</b> fancyzhx/amazon_polarity &nbsp;|&nbsp; "
            f"<b>Test split:</b> N={n_test} ({pos_pct:.2f}% positive, {neg_pct:.2f}% negative) &nbsp;|&nbsp; "
            f"<b>Seed:</b> 42",
            s_meta,
        )
    )

    story.append(Paragraph("Executive Summary", s_h1))
    story.append(
        Paragraph(
            f"We compared two TF-IDF baselines (Logistic Regression and Multinomial Naive Bayes) with a fine-tuned "
            f"<font face='Courier'>distilbert-base-uncased</font> classifier on {n_test:,} held-out Amazon reviews, and fit a "
            f"{len(lda_topics)}-topic LDA model on negative training reviews. DistilBERT reached <b>{t_f1_f:.3f}</b> macro F1 and "
            f"<b>{t_acc_f:.3f}</b> accuracy. Against the strongest baseline ({base_label}) it {verdict} on accuracy: "
            f"a <b>{f1_lift_pp:+.2f} pp</b> macro F1 difference and a <b>{err_red:.1f}%</b> relative error reduction "
            f"({sig_text}). Intervals in this report are {interval_desc}.",
            s_body,
        )
    )

    f1_entry = _stat_entry(stats, "distilbert", "macro_f1")
    f1_ci_txt = (
        f"95% CI {f1_entry['ci'][0]:.3f} to {f1_entry['ci'][1]:.3f}" if f1_entry
        else f"95% CI &plusmn;{approx_composite_ci(t_f1_f, n_test):.3f}"
    )
    kpi_4_lbl = "EVAL THROUGHPUT" if _is_valid_number(eval_sps) else "TEST REVIEWS"
    kpi_4_val = f"{float(eval_sps):.1f} rev/s" if _is_valid_number(eval_sps) else f"N={n_test}"
    kpi_4_sub = (
        f"loss={float(eval_loss):.3f}, {float(eval_runtime):.1f}s"
        if (_is_valid_number(eval_loss) and _is_valid_number(eval_runtime))
        else f"{pos_pct:.1f}% positive"
    )
    kpi_data = [
        [Paragraph("DISTILBERT MACRO F1", s_kpi_lbl), Paragraph("DIFFERENCE VS BEST BASELINE", s_kpi_lbl), Paragraph("ERROR REDUCTION", s_kpi_lbl), Paragraph(kpi_4_lbl, s_kpi_lbl)],
        [Paragraph(f"{t_f1_f:.3f}", s_kpi_val), Paragraph(f"{f1_lift_pp:+.2f} pp", s_kpi_val), Paragraph(f"{err_red:.1f}%", s_kpi_val), Paragraph(kpi_4_val, s_kpi_val)],
        [Paragraph(f1_ci_txt, s_kpi_sub), Paragraph(sig_short, s_kpi_sub), Paragraph(f"{1.0 - base_acc_f:.1%} &rarr; {1.0 - t_acc_f:.1%} error", s_kpi_sub), Paragraph(kpi_4_sub, s_kpi_sub)],
    ]
    kpi_table = Table(kpi_data, colWidths=[usable_width / 4.0] * 4)
    kpi_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
                ("BOX", (0, 0), (-1, -1), 0.75, BORDER),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    story.append(Spacer(1, 4))
    story.append(kpi_table)
    story.append(Spacer(1, 8))

    # Section 1
    story.append(Paragraph("1. Experimental Setup", s_h1))
    split_txt = (
        f"{int(n_train):,} training, {int(n_val):,} validation, and {n_test:,} test reviews"
        if _is_valid_number(n_train) and _is_valid_number(n_val)
        else f"{n_test:,} test reviews"
    )
    story.append(
        Paragraph(
            f"Reviews come from <font face='Courier'>fancyzhx/amazon_polarity</font> (0 = negative, 1 = positive), sampled with seed 42 into "
            f"{split_txt}. Validation rows are drawn from the training split and never overlap training rows; the test split is scored once, "
            f"after model selection. Text cleaning (<font face='Courier'>clean_text</font>) strips HTML, digits, and punctuation, lowercases, "
            f"and collapses whitespace. The test split holds {int(pos_support)} positive and {int(neg_support)} negative reviews.",
            s_body,
        )
    )
    setup_rows = [
        [hdr("Component"), hdr("Configuration"), hdr("Role")],
        [cell("TF-IDF + Logistic Regression"), cell("TfidfVectorizer(max_features=5000, unigrams and bigrams, English stop words except negations); LR(max_iter=1000, seed=42)"), cell("Linear baseline")],
        [cell("TF-IDF + Multinomial NB"), cell("Same TF-IDF matrix; MultinomialNB() default smoothing"), cell("Probabilistic baseline")],
        [cell("DistilBERT"), cell(f"distilbert-base-uncased, max_length=128, lr=2e-5, batch=8, {epochs_txt} epochs, weight_decay=0.01; best epoch by validation F1"), cell("Fine-tuned transformer")],
        [cell("Negative-review LDA"), cell(f"CountVectorizer(max_df=0.95, min_df=2, English stop words plus contraction fragments); LDA(k={len(lda_topics)}, online, max_iter=5)"), cell("Complaint topic discovery")],
    ]
    setup_table = make_table(setup_rows, [1.55 * inch, 3.75 * inch, usable_width - 5.3 * inch], center_from=3)
    story.append(KeepTogether([setup_table, Paragraph(f"{tl['setup']}. Pipeline configuration.", s_caption)]))

    # Section 2
    story.append(Paragraph("2. Evaluation", s_h1))
    if stats:
        intro = (
            f"{tl['perf']} reports accuracy and macro-averaged precision, recall, and F1 for all three models with 95% percentile bootstrap "
            f"intervals ({stats.get('n_bootstrap', 0):,} resamples of the test reviews, the same resamples for every model)."
        )
    else:
        intro = (
            f"{tl['perf']} reports accuracy and macro-averaged precision, recall, and F1. Accuracy intervals are binomial; the other "
            f"intervals use a variance inflation factor of 1.5 because per-review predictions were not available."
        )
    story.append(Paragraph(intro, s_body))

    perf_rows = [
        [hdr("Model"), hdr("Accuracy"), hdr("Macro precision"), hdr("Macro recall"), hdr("Macro F1")],
        [cell("TF-IDF + LR"), cell(_interval(stats, "lr", "accuracy", lr_acc_f, n_test, False)), cell(_interval(stats, "lr", "macro_precision", lr_p_f, n_test, True)), cell(_interval(stats, "lr", "macro_recall", lr_r_f, n_test, True)), cell(_interval(stats, "lr", "macro_f1", lr_f1_f, n_test, True))],
        [cell("Multinomial NB"), cell(_interval(stats, "nb", "accuracy", nb_acc_f, n_test, False)), cell(_interval(stats, "nb", "macro_precision", nb_p_f, n_test, True)), cell(_interval(stats, "nb", "macro_recall", nb_r_f, n_test, True)), cell(_interval(stats, "nb", "macro_f1", nb_f1_f, n_test, True))],
        [cell("DistilBERT", True), cell(_interval(stats, "distilbert", "accuracy", t_acc_f, n_test, False), True), cell(_interval(stats, "distilbert", "macro_precision", t_p_f, n_test, True), True), cell(_interval(stats, "distilbert", "macro_recall", t_r_f, n_test, True), True), cell(_interval(stats, "distilbert", "macro_f1", t_f1_f, n_test, True), True)],
    ]
    perf_table = make_table(perf_rows, [1.3 * inch] + [(usable_width - 1.3 * inch) / 4.0] * 4, bold_last=True)
    story.append(KeepTogether([perf_table, Paragraph(f"{tl['perf']}. Test-set performance (N={n_test}) with 95% intervals.", s_caption)]))

    fig1_img = Image("accuracy_chart.png", width=5.6 * inch, height=2.8 * inch)
    story.append(KeepTogether([fig1_img, Paragraph("Fig. 1. Accuracy, macro precision, macro recall, and macro F1 with 95% intervals.", s_caption)]))

    if stats:
        story.append(Paragraph("2.1 Paired Model Comparison", s_h2))
        pair_sentences = []
        for other in ("lr", "nb"):
            pr = _find_pair(stats, "distilbert", other)
            if pr:
                gap = pr["accuracy_diff"]
                pair_sentences.append(
                    f"over {MODEL_KEYS[other]} the accuracy gap is <b>{gap['value'] * 100:+.2f} pp</b> "
                    f"(95% CI {gap['ci'][0] * 100:+.2f} to {gap['ci'][1] * 100:+.2f}; McNemar {_format_pvalue(float(pr['mcnemar']['p_value']))})"
                )
        story.append(
            Paragraph(
                f"All models scored the same {n_test:,} reviews, so differences are tested with paired methods rather than as independent samples. "
                f"For DistilBERT, " + "; ".join(pair_sentences) + ". "
                f"McNemar's exact test uses only the reviews on which the two models disagree.",
                s_body,
            )
        )
        pair_rows = [[hdr("Comparison"), hdr("Accuracy gap, pp [95% CI]"), hdr("Macro F1 gap, pp [95% CI]"), hdr("McNemar p"), hdr("Only first / only second correct")]]
        for pr in stats.get("pairwise", []):
            a_lbl, b_lbl = MODEL_KEYS.get(pr["a"], pr["a"]), MODEL_KEYS.get(pr["b"], pr["b"])
            ad, fd, mc = pr["accuracy_diff"], pr["macro_f1_diff"], pr["mcnemar"]
            pair_rows.append([
                cell(f"{a_lbl} vs {b_lbl}"),
                cell(f"{ad['value'] * 100:+.2f} [{ad['ci'][0] * 100:+.2f}, {ad['ci'][1] * 100:+.2f}]"),
                cell(f"{fd['value'] * 100:+.2f} [{fd['ci'][0] * 100:+.2f}, {fd['ci'][1] * 100:+.2f}]"),
                cell(f"{float(mc['p_value']):.4f}"),
                cell(f"{mc['a_only_correct']} / {mc['b_only_correct']}"),
            ])
        pair_table = make_table(pair_rows, [1.75 * inch, 1.6 * inch, 1.6 * inch, 0.8 * inch, usable_width - 5.75 * inch])
        story.append(KeepTogether([pair_table, Paragraph(f"{tl['pair']}. Paired comparisons on identical test reviews.", s_caption)]))

        story.append(Paragraph("2.2 Ranking Quality, Calibration, and Errors", s_h2))
        d_stats = stats["models"].get("distilbert", {})
        story.append(
            Paragraph(
                f"{tl['rel']} adds ROC-AUC, Brier score, and expected calibration error (ECE, 10 confidence bins) alongside the error counts at a 0.5 threshold. "
                f"Lower Brier and ECE mean the predicted probabilities track observed accuracy more closely. "
                f"DistilBERT: ROC-AUC {d_stats.get('roc_auc', {}).get('value', float('nan')):.3f}, Brier {d_stats.get('brier', float('nan')):.3f}, ECE {d_stats.get('ece', float('nan')):.3f}.",
                s_body,
            )
        )
        rel_rows = [[hdr("Model"), hdr("ROC-AUC [95% CI]"), hdr("Brier"), hdr("ECE"), hdr("False positives"), hdr("False negatives")]]
        for key in ("lr", "nb", "distilbert"):
            m = stats["models"].get(key)
            if not m:
                continue
            auc = m.get("roc_auc", {})
            rel_rows.append([
                cell(MODEL_KEYS[key], key == "distilbert"),
                cell(f"{auc.get('value', float('nan')):.3f} [{auc.get('ci', [float('nan')] * 2)[0]:.3f}, {auc.get('ci', [float('nan')] * 2)[1]:.3f}]", key == "distilbert"),
                cell(f"{m.get('brier', float('nan')):.3f}", key == "distilbert"),
                cell(f"{m.get('ece', float('nan')):.3f}", key == "distilbert"),
                cell(str(m["confusion"]["fp"]), key == "distilbert"),
                cell(str(m["confusion"]["fn"]), key == "distilbert"),
            ])
        rel_table = make_table(rel_rows, [1.4 * inch, 1.7 * inch, 0.8 * inch, 0.8 * inch, 1.1 * inch, usable_width - 5.8 * inch])
        story.append(KeepTogether([rel_table, Paragraph(f"{tl['rel']}. ROC-AUC, calibration, and error counts (positive class = positive review).", s_caption)]))
    else:
        story.append(Paragraph("2.1 Significance", s_h2))
        z_lr, p_lr = calc_two_proportion_ztest(t_acc_f, lr_acc_f, n_test, n_test)
        z_nb, p_nb = calc_two_proportion_ztest(t_acc_f, nb_acc_f, n_test, n_test)
        story.append(
            Paragraph(
                f"Without per-review predictions, accuracy gaps use an independent two-proportion z-test, which ignores that the models scored the same reviews "
                f"and is therefore conservative. Versus TF-IDF + LR: z = {z_lr:.2f} ({_format_pvalue(p_lr)}); versus Multinomial NB: z = {z_nb:.2f} ({_format_pvalue(p_nb)}). "
                f"Run <font face='Courier'>src/evaluation_stats.py</font> for paired tests.",
                s_body,
            )
        )

    if has_per_class:
        lr0, lr1 = baseline_metrics["lr_report"]["0"], baseline_metrics["lr_report"]["1"]
        nb0, nb1 = baseline_metrics["nb_report"]["0"], baseline_metrics["nb_report"]["1"]
        story.append(Paragraph("2.3 Baseline Class-Level Behavior" if stats else "2.2 Baseline Class-Level Behavior", s_h2))
        story.append(
            Paragraph(
                f"TF-IDF + LR recalls {float(lr0['recall']):.3f} of negative and {float(lr1['recall']):.3f} of positive reviews. "
                f"Multinomial NB recalls {float(nb0['recall']):.3f} of negative and {float(nb1['recall']):.3f} of positive reviews, "
                f"with precision {float(nb0['precision']):.3f} (negative) and {float(nb1['precision']):.3f} (positive). "
                f"{tl['cls']} and Fig. 2 give the full breakdown.",
                s_body,
            )
        )
        cls_rows = [[hdr("Model"), hdr("Class"), hdr("Precision"), hdr("Recall"), hdr("F1"), hdr("Support")]]
        for name, c0, c1 in (("TF-IDF + LR", lr0, lr1), ("Multinomial NB", nb0, nb1)):
            for label, c in (("0 (negative)", c0), ("1 (positive)", c1)):
                cls_rows.append([cell(name), cell(label), cell(f"{float(c['precision']):.3f}"), cell(f"{float(c['recall']):.3f}"), cell(f"{float(c['f1-score']):.3f}"), cell(f"{int(c['support'])}")])
        cls_table = make_table(cls_rows, [1.5 * inch, 1.2 * inch, 1.1 * inch, 1.1 * inch, 1.1 * inch, usable_width - 6.0 * inch], center_from=2)
        story.append(KeepTogether([cls_table, Paragraph(f"{tl['cls']}. Per-class precision, recall, F1, and support for the baselines.", s_caption)]))
        fig2_img = Image("class_metrics_chart.png", width=4.9 * inch, height=2.11 * inch)
        story.append(KeepTogether([fig2_img, Paragraph("Fig. 2. Per-class metrics for the baselines.", s_caption)]))

    # Section 3
    story.append(Paragraph("3. Complaint Topics (LDA)", s_h1))
    story.append(
        Paragraph(
            f"LDA with k={len(lda_topics)} components was fit on negative training reviews (<font face='Courier'>label == 0</font>). "
            f"{tl['lda']} lists the ten highest-weight terms per topic. Topics are unlabeled model output; reading them as themes is a manual judgment.",
            s_body,
        )
    )
    topic_rows = [[hdr("Topic"), hdr("Top 10 terms")]]
    for topic_id in sorted(lda_topics.keys()):
        topic_rows.append([cell(f"Topic {topic_id + 1}"), cell(escape(str(lda_topics[topic_id]), quote=False))])
    topic_table = make_table(topic_rows, [0.95 * inch, usable_width - 0.95 * inch], center_from=2)
    story.append(KeepTogether([topic_table, Paragraph(f"{tl['lda']}. Top terms per LDA topic (k={len(lda_topics)}).", s_caption)]))

    all_topic_tokens = " ".join(lda_topics.values()).split()
    leftovers = [tok for tok in ("dont", "doesnt", "didnt", "isnt", "cant", "wont", "im", "ive") if tok in all_topic_tokens]
    if leftovers:
        story.append(
            Paragraph(
                f"Contraction fragments ({', '.join(leftovers)}) still appear in the topic terms, so the stop-word list needs extending.",
                s_body,
            )
        )

    # Section 4
    story.append(Paragraph("4. Limitations and Next Steps", s_h1))
    if f1_entry:
        width_pp = (f1_entry["ci"][1] - f1_entry["ci"][0]) * 100.0
        size_item = (
            f"<b>Sample size:</b> the 95% interval for DistilBERT macro F1 spans {width_pp:.1f} pp at N={n_test:,}. "
            f"A larger test sample would narrow it; interval width shrinks roughly with the square root of N."
        )
        pred_item = (
            "<b>Calibration estimates are noisy:</b> ECE uses 10 bins and each bin holds few reviews at the confidence extremes, so small ECE differences between models should not be over-read."
        )
    else:
        size_item = f"<b>Sample size:</b> N={n_test:,} test reviews give wide intervals. A larger test sample would narrow them."
        pred_item = "<b>Missing per-review predictions:</b> ROC-AUC, calibration, and paired tests need <font face='Courier'>test_predictions.json</font>."
    train_item = (
        f"<b>Training budget:</b> DistilBERT saw {int(n_train):,} training reviews for {epochs_txt} epochs, with the best epoch picked on {int(n_val):,} validation reviews. "
        f"No learning-rate or sequence-length search was run."
        if _is_valid_number(n_train) and _is_valid_number(n_val)
        else "<b>Training budget:</b> no learning-rate or sequence-length search was run."
    )
    qa_items = [
        size_item,
        pred_item,
        train_item,
        f"<b>Topic count:</b> k={len(lda_topics)} was fixed, not chosen by coherence or perplexity.",
        "<b>Scope:</b> one platform, binary labels, and no per-category or domain-shift evaluation.",
        f"<b>Latency:</b> DistilBERT scored {kpi_4_val} on CPU; TF-IDF + LR runs in sub-millisecond time and can serve as a fast first pass.",
    ]
    for item in qa_items:
        story.append(Paragraph(f"&bull; &nbsp; {item}", s_bullet))

    story.append(Paragraph("5. References", s_h1))
    refs = [
        "[1] V. Sanh, L. Debut, J. Chaumond, and T. Wolf, \"DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter,\" <i>arXiv:1910.01108</i>, 2019.",
        "[2] A. Vaswani et al., \"Attention is all you need,\" in <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, 2017.",
        "[3] D. M. Blei, A. Y. Ng, and M. I. Jordan, \"Latent Dirichlet Allocation,\" <i>Journal of Machine Learning Research</i>, vol. 3, pp. 993-1022, 2003.",
        "[4] F. Pedregosa et al., \"Scikit-learn: Machine Learning in Python,\" <i>Journal of Machine Learning Research</i>, vol. 12, pp. 2825-2830, 2011.",
        "[5] Q. McNemar, \"Note on the sampling error of the difference between correlated proportions or percentages,\" <i>Psychometrika</i>, vol. 12, pp. 153-157, 1947.",
        "[6] B. Efron and R. J. Tibshirani, <i>An Introduction to the Bootstrap</i>, Chapman and Hall, 1993.",
    ]
    for ref in refs:
        story.append(Paragraph(ref, s_ref))

    doc.build(story)
    print("Report generated successfully as 'report.pdf'")


if __name__ == "__main__":
    build_pdf_report()
