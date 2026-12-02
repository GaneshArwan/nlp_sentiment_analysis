import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "src"))

from lr_inference import MAX_CHARS, load_lr_model, score_review  # noqa: E402

REPO_URL = "https://github.com/GaneshArwan/nlp_sentiment_analysis"
COLAB_URL = "https://colab.research.google.com/github/GaneshArwan/nlp_sentiment_analysis/blob/main/notebooks/nlp_sentiment_pipeline.ipynb"

MODEL_ORDER = ["lr", "nb", "distilbert"]
MODEL_LABELS = {
    "lr": "TF-IDF + LR",
    "nb": "Multinomial NB",
    "distilbert": "DistilBERT",
}
MODEL_COLORS = {"lr": "#8896AB", "nb": "#C4A35A", "distilbert": "#1B365D"}
METRIC_LABELS = {
    "accuracy": "Accuracy",
    "macro_f1": "Macro F1",
    "macro_precision": "Macro precision",
    "macro_recall": "Macro recall",
}
EXAMPLES = {
    "Write your own": "",
    "Positive: battery and value": "Battery lasts all day and setup took two minutes. Great value for the price.",
    "Negative: failure and support": "Stopped working after a week and customer support never replied. Not worth the money.",
    "Mixed: good looks, weak story": "The movie looks great but the story is not good and the ending is a letdown.",
}

st.set_page_config(page_title="Review sentiment benchmark", layout="wide")


def _is_valid_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def load_data(filepath: str) -> Optional[Dict[str, Any]]:
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return None
        return data
    except (OSError, json.JSONDecodeError, ValueError):
        return None


def calc_ci(p: float, n: int) -> float:
    if not _is_valid_number(p):
        return 0.0
    p_clamped = min(max(float(p), 0.0), 1.0)
    n_safe = max(int(n), 1)
    return float(1.96 * np.sqrt((p_clamped * (1.0 - p_clamped)) / n_safe))


def calc_composite_ci(p: float, n: int) -> float:
    if not _is_valid_number(p):
        return 0.0
    p_clamped = min(max(float(p), 0.0), 1.0)
    n_safe = max(int(n), 1)
    return float(1.96 * np.sqrt(1.5 * (p_clamped * (1.0 - p_clamped)) / n_safe))


def _metric(value: Any, half_width: float) -> Dict[str, Any]:
    v = float(value) if _is_valid_number(value) else 0.0
    return {"value": v, "ci": [max(v - half_width, 0.0), min(v + half_width, 1.0)]}


def fallback_results(baseline: Dict[str, Any], transformer: Dict[str, Any], n_test: int) -> Dict[str, Any]:
    """Approximate intervals used only when evaluation_stats.json is unavailable."""
    models: Dict[str, Any] = {}
    for key, report_key, acc_key in (("lr", "lr_report", "lr_accuracy"), ("nb", "nb_report", "nb_accuracy")):
        macro = baseline.get(report_key, {}).get("macro avg", {})
        acc = baseline.get(acc_key)
        models[key] = {
            "label": MODEL_LABELS[key],
            "accuracy": _metric(acc, calc_ci(acc, n_test)),
            "macro_precision": _metric(macro.get("precision"), calc_composite_ci(macro.get("precision"), n_test)),
            "macro_recall": _metric(macro.get("recall"), calc_composite_ci(macro.get("recall"), n_test)),
            "macro_f1": _metric(macro.get("f1-score"), calc_composite_ci(macro.get("f1-score"), n_test)),
        }
    t = transformer
    models["distilbert"] = {
        "label": MODEL_LABELS["distilbert"],
        "accuracy": _metric(t.get("eval_accuracy"), calc_ci(t.get("eval_accuracy"), n_test)),
        "macro_precision": _metric(t.get("eval_precision"), calc_composite_ci(t.get("eval_precision"), n_test)),
        "macro_recall": _metric(t.get("eval_recall"), calc_composite_ci(t.get("eval_recall"), n_test)),
        "macro_f1": _metric(t.get("eval_f1"), calc_composite_ci(t.get("eval_f1"), n_test)),
    }
    return {"n_test": n_test, "models": models, "pairwise": [], "approximate": True}


def fmt_ci(metric: Dict[str, Any]) -> str:
    return f"{metric['ci'][0]:.3f} to {metric['ci'][1]:.3f}"


def find_pair(results: Dict[str, Any], a: str, b: str) -> Optional[Dict[str, Any]]:
    for pair in results.get("pairwise", []):
        if pair.get("a") == a and pair.get("b") == b:
            return pair
    return None


def best_baseline(models: Dict[str, Any]) -> str:
    candidates = [k for k in ("lr", "nb") if k in models]
    return max(candidates, key=lambda k: models[k]["macro_f1"]["value"])


def headline_sentence(results: Dict[str, Any]) -> str:
    models = results["models"]
    if "distilbert" not in models:
        return "Transformer results are not available yet."
    base_key = best_baseline(models)
    d, b = models["distilbert"], models[base_key]
    diff_pp = (d["macro_f1"]["value"] - b["macro_f1"]["value"]) * 100.0
    text = (
        f"DistilBERT reaches {d['macro_f1']['value']:.3f} macro F1 (95% CI {fmt_ci(d['macro_f1'])}) "
        f"against {b['macro_f1']['value']:.3f} for the strongest baseline, {b['label']}, a gap of {diff_pp:+.1f} points."
    )
    pair = find_pair(results, "distilbert", base_key)
    if pair:
        p_val = pair["mcnemar"]["p_value"]
        text += f" The paired McNemar test on the same reviews gives {'p < 0.001' if p_val < 0.001 else f'p = {p_val:.3f}'}."
    return text


def interval_chart(models: Dict[str, Any], metric_key: str, metric_label: str) -> alt.Chart:
    rows = [
        {
            "Model": MODEL_LABELS.get(k, models[k]["label"]),
            "Value": models[k][metric_key]["value"],
            "Low": models[k][metric_key]["ci"][0],
            "High": models[k][metric_key]["ci"][1],
        }
        for k in MODEL_ORDER if k in models
    ]
    df = pd.DataFrame(rows)
    low = max(0.0, math.floor((df["Low"].min() - 0.02) * 20) / 20)
    x_scale = alt.Scale(domain=[low, 1.0])
    colors = alt.Scale(domain=[r["Model"] for r in rows], range=[MODEL_COLORS[k] for k in MODEL_ORDER if k in models])
    base = alt.Chart(df).encode(
        y=alt.Y("Model:N", sort=None, title=None, axis=alt.Axis(labelLimit=220)),
        color=alt.Color("Model:N", scale=colors, legend=None),
    )
    whisker = base.mark_rule(strokeWidth=3).encode(x=alt.X("Low:Q", scale=x_scale, title=f"{metric_label} (point estimate and 95% interval)"), x2="High")
    point = base.mark_point(filled=True, size=150, opacity=1).encode(
        x=alt.X("Value:Q", scale=x_scale),
        tooltip=["Model", alt.Tooltip("Value:Q", format=".3f"), alt.Tooltip("Low:Q", format=".3f"), alt.Tooltip("High:Q", format=".3f")],
    )
    label = base.mark_text(dy=-18, fontSize=12).encode(x=alt.X("Value:Q", scale=x_scale), text=alt.Text("Value:Q", format=".3f"))
    return (whisker + point + label).properties(height=170)


def confusion_chart(label: str, conf: Dict[str, int], color: str) -> alt.Chart:
    cells = [
        ("Negative", "Negative", conf["tn"], conf["tn"] + conf["fp"]),
        ("Negative", "Positive", conf["fp"], conf["tn"] + conf["fp"]),
        ("Positive", "Negative", conf["fn"], conf["fn"] + conf["tp"]),
        ("Positive", "Positive", conf["tp"], conf["fn"] + conf["tp"]),
    ]
    df = pd.DataFrame(
        [
            {"Actual": a, "Predicted": p, "Count": c, "Share": (c / t if t else 0.0), "Text": f"{c} ({(c / t if t else 0.0):.0%})"}
            for a, p, c, t in cells
        ]
    )
    order = ["Negative", "Positive"]
    base = alt.Chart(df, title=label).encode(
        x=alt.X("Predicted:N", sort=order, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Actual:N", sort=order),
    )
    heat = base.mark_rect().encode(color=alt.Color("Share:Q", scale=alt.Scale(domain=[0, 1], range=["#F4F6F9", color]), legend=None))
    text = base.mark_text(fontSize=13).encode(
        text="Text:N",
        color=alt.condition(alt.datum.Share > 0.5, alt.value("white"), alt.value("#1A202C")),
    )
    return (heat + text).properties(height=200)


def reliability_chart(models: Dict[str, Any]) -> alt.Chart:
    rows: List[Dict[str, Any]] = []
    for k in MODEL_ORDER:
        label = MODEL_LABELS.get(k, models.get(k, {}).get("label", k))
        for b in models.get(k, {}).get("reliability", []):
            rows.append({"Model": label, "Confidence": b["mean_conf"], "Accuracy": b["accuracy"], "Reviews": b["count"]})
    df = pd.DataFrame(rows)
    low = max(0.0, min(0.5, math.floor(min(df["Accuracy"].min(), df["Confidence"].min()) * 10) / 10))
    scale = alt.Scale(domain=[low, 1.0])
    colors = alt.Scale(domain=[MODEL_LABELS[k] for k in MODEL_ORDER if k in models], range=[MODEL_COLORS[k] for k in MODEL_ORDER if k in models])
    lines = alt.Chart(df).mark_line(point=True).encode(
        x=alt.X("Confidence:Q", scale=scale, title="Mean predicted confidence"),
        y=alt.Y("Accuracy:Q", scale=scale, title="Observed accuracy"),
        color=alt.Color("Model:N", scale=colors, legend=alt.Legend(orient="top", title=None, labelLimit=180)),
        tooltip=["Model", alt.Tooltip("Confidence:Q", format=".3f"), alt.Tooltip("Accuracy:Q", format=".3f"), "Reviews"],
    )
    diagonal = alt.Chart(pd.DataFrame({"x": [low, 1.0], "y": [low, 1.0]})).mark_line(strokeDash=[5, 4], color="#718096").encode(x="x:Q", y="y:Q")
    return (diagonal + lines).properties(height=320)


def render_results(results: Dict[str, Any], n_test: int) -> None:
    models = results["models"]
    st.markdown(headline_sentence(results))
    if results.get("approximate"):
        st.warning("evaluation_stats.json was not found. Intervals are rough approximations; run src/evaluation_stats.py for bootstrap intervals.")

    if "distilbert" in models:
        d = models["distilbert"]
        base = models[best_baseline(models)]
        cols = st.columns(4)
        cols[0].metric("DistilBERT macro F1", f"{d['macro_f1']['value']:.3f}", help=f"95% CI {fmt_ci(d['macro_f1'])}", border=True)
        cols[1].metric("DistilBERT accuracy", f"{d['accuracy']['value']:.3f}", help=f"95% CI {fmt_ci(d['accuracy'])}", border=True)
        gain = (d["macro_f1"]["value"] - base["macro_f1"]["value"]) * 100.0
        cols[2].metric("F1 lift vs baseline", f"{gain:+.1f} pts", help=f"Macro F1 versus {base['label']}", border=True)
        cols[3].metric("Test reviews", f"{n_test:,}", border=True)

    metric_key = st.selectbox("Metric", list(METRIC_LABELS), format_func=lambda k: METRIC_LABELS[k], index=1)
    st.altair_chart(interval_chart(models, metric_key, METRIC_LABELS[metric_key]), width="stretch")

    table = pd.DataFrame(
        [
            {
                "Model": models[k]["label"],
                "Accuracy": models[k]["accuracy"]["value"],
                "Macro precision": models[k]["macro_precision"]["value"],
                "Macro recall": models[k]["macro_recall"]["value"],
                "Macro F1": models[k]["macro_f1"]["value"],
                "ROC-AUC": models[k].get("roc_auc", {}).get("value"),
            }
            for k in MODEL_ORDER if k in models
        ]
    )
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={c: st.column_config.NumberColumn(format="%.3f") for c in table.columns if c != "Model"},
    )
    with st.expander("95% intervals for every metric"):
        long_rows = []
        for k in MODEL_ORDER:
            if k not in models:
                continue
            for mk, ml in {**METRIC_LABELS, "roc_auc": "ROC-AUC"}.items():
                m = models[k].get(mk)
                if m:
                    long_rows.append({"Model": models[k]["label"], "Metric": ml, "Estimate": m["value"], "CI low": m["ci"][0], "CI high": m["ci"][1]})
        st.dataframe(
            pd.DataFrame(long_rows),
            hide_index=True,
            width="stretch",
            column_config={c: st.column_config.NumberColumn(format="%.3f") for c in ("Estimate", "CI low", "CI high")},
        )


def render_reliability(results: Dict[str, Any]) -> None:
    models = results["models"]
    if results.get("approximate"):
        st.info("This tab needs evaluation_stats.json. Run `python src/evaluation_stats.py` after both models have written test predictions.")
        return

    st.subheader("Do the models differ beyond chance?")
    st.caption("Every model scored the same test reviews, so differences use a paired bootstrap and McNemar's exact test instead of two independent samples.")
    rows = []
    for pair in results.get("pairwise", []):
        a = MODEL_LABELS.get(pair["a"], models[pair["a"]]["label"])
        b = MODEL_LABELS.get(pair["b"], models[pair["b"]]["label"])
        diff = pair["accuracy_diff"]
        mc = pair["mcnemar"]
        rows.append(
            {
                "Comparison": f"{a} vs {b}",
                "Acc gap (pts)": diff["value"] * 100.0,
                "CI low": diff["ci"][0] * 100.0,
                "CI high": diff["ci"][1] * 100.0,
                "McNemar p": mc["p_value"],
                "Discordant (A / B)": f"{mc['a_only_correct']} / {mc['b_only_correct']}",
            }
        )
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch",
        column_config={
            "Acc gap (pts)": st.column_config.NumberColumn(format="%+.2f"),
            "CI low": st.column_config.NumberColumn(format="%+.2f"),
            "CI high": st.column_config.NumberColumn(format="%+.2f"),
            "McNemar p": st.column_config.NumberColumn(format="%.4f"),
        },
    )

    st.subheader("Where each model errs")
    st.caption("Cells show review counts and the share of each actual class.")
    cols = st.columns(len([k for k in MODEL_ORDER if k in models]))
    for col, k in zip(cols, [k for k in MODEL_ORDER if k in models]):
        with col:
            st.altair_chart(confusion_chart(models[k]["label"], models[k]["confusion"], MODEL_COLORS[k]), width="stretch")

    st.subheader("Are the probabilities trustworthy?")
    left, right = st.columns([3, 2])
    with left:
        st.altair_chart(reliability_chart(models), width="stretch")
    with right:
        st.dataframe(
            pd.DataFrame(
                [
                    {"Model": models[k]["label"], "Brier": models[k]["brier"], "ECE": models[k]["ece"]}
                    for k in MODEL_ORDER if k in models
                ]
            ),
            hide_index=True,
            width="stretch",
            column_config={c: st.column_config.NumberColumn(format="%.3f") for c in ("Brier", "ECE")},
        )
        st.caption("Lower is better for both. Points below the dashed line mean the model is more confident than it is accurate.")


def render_topics(lda_topics: Dict[str, Any]) -> None:
    st.markdown("Five topics from an unsupervised model fit on negative training reviews. Terms are ordered by weight within each topic.")

    def sort_key(item: Any) -> int:
        try:
            return int(item[0])
        except (TypeError, ValueError):
            return 0

    for idx, (key, terms) in enumerate(sorted(lda_topics.items(), key=sort_key), start=1):
        words = re.findall(r"[A-Za-z]+", str(terms))
        with st.container(border=True):
            left, right = st.columns([1, 6])
            left.markdown(f"**Topic {idx}**")
            right.markdown(" ".join(f":gray-badge[{w}]" for w in words))


def render_try_it() -> None:
    model_path = BASE_DIR / "lr_model.json"
    if not model_path.exists():
        st.info("lr_model.json is missing. Run `python src/baseline_models.py` to export it.")
        return
    st.markdown(
        "Score a review with the TF-IDF + Logistic Regression baseline and see which terms drive the result. "
        "DistilBERT is the stronger model, but it needs PyTorch, which this free-tier deployment does not install."
    )
    example = st.selectbox("Start from an example", list(EXAMPLES))
    with st.form("score_form"):
        text = st.text_area("Review text", value=EXAMPLES[example], max_chars=MAX_CHARS, height=140, key=f"review_{example}")
        submitted = st.form_submit_button("Score review")
    if not submitted:
        return
    if not text.strip():
        st.warning("Enter some review text first.")
        return

    result = score_review(text, load_lr_model(str(model_path)))
    p_pos = result["p_pos"]
    cols = st.columns(2)
    cols[0].metric("Prediction", "Positive" if p_pos >= 0.5 else "Negative", border=True)
    cols[1].metric("Positive probability", f"{p_pos:.1%}", border=True)
    st.progress(float(min(max(p_pos, 0.0), 1.0)))
    if result["known_terms"] == 0:
        st.warning("None of the words in this text are in the model vocabulary, so the score reflects only the model intercept.")
        return
    left, right = st.columns(2)
    for col, title, items in ((left, "Pushes toward positive", result["positive"]), (right, "Pushes toward negative", result["negative"])):
        with col:
            st.markdown(f"**{title}**")
            if items:
                st.dataframe(
                    pd.DataFrame(items, columns=["Term", "Contribution"]),
                    hide_index=True,
                    width="stretch",
                    column_config={"Contribution": st.column_config.NumberColumn(format="%+.3f")},
                )
            else:
                st.caption("No terms in this direction.")


def render_method(results: Dict[str, Any], transformer: Dict[str, Any], baseline: Dict[str, Any]) -> None:
    n_train, n_val = transformer.get("n_train"), transformer.get("n_validation")
    split = f"{n_train:,} training, {n_val:,} validation, and {results['n_test']:,} test reviews" if n_train and n_val else f"{results['n_test']:,} test reviews"
    st.markdown(
        f"""
**Data.** Amazon product reviews from `fancyzhx/amazon_polarity` (binary labels), sampled with seed 42 into {split}. Validation rows come from the training split and never overlap training rows; the test split is used once for the final scores.

**Models.**
- TF-IDF (up to 5,000 unigram and bigram features, negation words kept) with Logistic Regression and with Multinomial Naive Bayes.
- DistilBERT (`distilbert-base-uncased`) fine-tuned with the Hugging Face Trainer; the epoch with the best validation F1 is kept.
- LDA on negative training reviews for complaint topics.

**Statistics.** Intervals are percentile bootstrap intervals (resampling test reviews, shared across models). Accuracy also has a Wilson interval in `evaluation_stats.json`. Model pairs are compared with McNemar's exact test and a paired bootstrap of the accuracy gap. Calibration uses the Brier score and expected calibration error with 10 confidence bins.

**Limits.**
- The models are trained on a small sample; scores describe this sample, not all Amazon reviews.
- Reviews come from one platform and one period; domain shift is untested.
- Topic labels are an interpretation of unsupervised output, not ground truth.
"""
    )
    if results.get("approximate"):
        st.caption("Intervals shown on this page are approximate because evaluation_stats.json is missing.")


def render_sidebar(transformer: Dict[str, Any]) -> None:
    with st.sidebar:
        st.markdown("**Review sentiment benchmark**")
        st.caption("TF-IDF baselines against fine-tuned DistilBERT on Amazon product reviews, with complaint topic discovery.")
        st.link_button("Source code", REPO_URL, width="stretch")
        st.link_button("Run the pipeline in Colab", COLAB_URL, width="stretch")
        report = BASE_DIR / "report.pdf"
        if report.exists():
            st.download_button("Download PDF report", data=report.read_bytes(), file_name="report.pdf", mime="application/pdf", width="stretch")


def main() -> None:
    baseline = load_data(str(BASE_DIR / 'baseline_metrics.json'))
    lda_topics = load_data(str(BASE_DIR / 'lda_topics.json'))
    transformer = load_data(str(BASE_DIR / 'transformer_metrics.json'))
    stats = load_data(str(BASE_DIR / 'evaluation_stats.json'))

    st.title("Review sentiment benchmark")

    if not (baseline and lda_topics and transformer):
        st.warning("Metric files are missing. Run the training pipeline first (see the README).")
        return

    if stats and isinstance(stats.get("models"), dict) and stats["models"]:
        results = {**stats, "approximate": False}
        raw_n = stats.get("n_test")
        n_test = max(int(raw_n), 1) if _is_valid_number(raw_n) else 1
    else:
        raw_n = baseline.get('n_test_samples')
        n_test = max(int(raw_n), 1) if _is_valid_number(raw_n) else 400
        results = fallback_results(baseline, transformer, n_test)

    st.caption(f"Amazon product reviews, scored on {n_test:,} held-out test reviews. Intervals are 95%.")
    render_sidebar(transformer)

    tab_results, tab_reliability, tab_topics, tab_try, tab_method = st.tabs(
        ["Results", "Reliability", "Complaint topics", "Try it", "Method and limits"]
    )
    with tab_results:
        render_results(results, n_test)
    with tab_reliability:
        render_reliability(results)
    with tab_topics:
        render_topics(lda_topics)
    with tab_try:
        render_try_it()
    with tab_method:
        render_method(results, transformer, baseline)


if __name__ == "__main__":
    main()
