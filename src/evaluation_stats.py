"""Paired evaluation statistics computed from persisted test-set probabilities.

All models are scored on the same test reviews, so intervals come from a paired
bootstrap (shared resamples) and model comparisons use McNemar's exact test.
"""

import json
import math
import os
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

PREDICTIONS_PATH = "test_predictions.json"
STATS_PATH = "evaluation_stats.json"
MODEL_LABELS: Dict[str, str] = {
    "lr": "TF-IDF + Logistic Regression",
    "nb": "TF-IDF + Multinomial NB",
    "distilbert": "DistilBERT",
}
PAIRS: List[Tuple[str, str]] = [("distilbert", "lr"), ("distilbert", "nb"), ("lr", "nb")]
Z_95 = 1.96


def _r(value: float) -> float:
    return round(float(value), 6)


def save_model_predictions(
    name: str,
    y_true: Sequence[int],
    p_pos: Sequence[float],
    path: str = PREDICTIONS_PATH,
) -> None:
    """Merge one model's positive-class probabilities into the shared predictions file."""
    labels = [int(v) for v in y_true]
    payload: Dict[str, Any] = {"y_true": labels, "models": {}}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        if existing.get("y_true") == labels:
            payload = existing
        else:
            print(f"Test labels changed; discarding stale predictions in {path}.")
    payload["models"][name] = {"p_pos": [round(float(p), 6) for p in p_pos]}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f)


def wilson_interval(successes: int, n: int, z: float = Z_95) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    n_safe = max(int(n), 1)
    phat = min(max(successes / n_safe, 0.0), 1.0)
    denom = 1.0 + z * z / n_safe
    center = (phat + z * z / (2.0 * n_safe)) / denom
    half = z * math.sqrt(phat * (1.0 - phat) / n_safe + z * z / (4.0 * n_safe * n_safe)) / denom
    return max(center - half, 0.0), min(center + half, 1.0)


def _safe_div(num: Any, den: Any) -> np.ndarray:
    num_f = np.asarray(num, dtype=float)
    den_f = np.asarray(den, dtype=float)
    return np.divide(num_f, den_f, out=np.zeros_like(num_f), where=den_f > 0)


def _counts(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[np.ndarray, ...]:
    tp = ((y_true == 1) & (y_pred == 1)).sum(axis=-1)
    fp = ((y_true == 0) & (y_pred == 1)).sum(axis=-1)
    fn = ((y_true == 1) & (y_pred == 0)).sum(axis=-1)
    tn = ((y_true == 0) & (y_pred == 0)).sum(axis=-1)
    return tp, fp, fn, tn


def macro_scores(tp: Any, fp: Any, fn: Any, tn: Any) -> Dict[str, np.ndarray]:
    """Accuracy and macro-averaged precision, recall, F1 from confusion counts."""
    p1, r1 = _safe_div(tp, tp + fp), _safe_div(tp, tp + fn)
    p0, r0 = _safe_div(tn, tn + fn), _safe_div(tn, tn + fp)
    f1_pos = _safe_div(2 * np.asarray(tp), 2 * np.asarray(tp) + fp + fn)
    f1_neg = _safe_div(2 * np.asarray(tn), 2 * np.asarray(tn) + fn + fp)
    total = np.asarray(tp) + fp + fn + tn
    return {
        "accuracy": _safe_div(np.asarray(tp) + tn, total),
        "macro_precision": (p0 + p1) / 2.0,
        "macro_recall": (r0 + r1) / 2.0,
        "macro_f1": (f1_neg + f1_pos) / 2.0,
    }


def calibration(y_true: np.ndarray, p_pos: np.ndarray, n_bins: int = 10) -> Dict[str, Any]:
    """Brier score, expected calibration error, and reliability bins (confidence in [0.5, 1])."""
    y = y_true.astype(float)
    brier = float(np.mean((p_pos - y) ** 2))
    pred = (p_pos >= 0.5).astype(int)
    conf = np.maximum(p_pos, 1.0 - p_pos)
    correct = (pred == y_true).astype(float)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    bins: List[Dict[str, float]] = []
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        upper_ok = conf <= edges[i + 1] if i == n_bins - 1 else conf < edges[i + 1]
        mask = (conf >= edges[i]) & upper_ok
        count = int(mask.sum())
        if count == 0:
            continue
        mean_conf = float(conf[mask].mean())
        acc = float(correct[mask].mean())
        ece += (count / n) * abs(acc - mean_conf)
        bins.append({"mean_conf": _r(mean_conf), "accuracy": _r(acc), "count": count})
    return {"brier": _r(brier), "ece": _r(ece), "reliability": bins}


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> Dict[str, Any]:
    """Exact two-sided McNemar test on paired correctness vectors."""
    only_a = int(np.sum(correct_a & ~correct_b))
    only_b = int(np.sum(~correct_a & correct_b))
    discordant = only_a + only_b
    p_value = 1.0 if discordant == 0 else float(binomtest(min(only_a, only_b), discordant, 0.5).pvalue)
    return {"a_only_correct": only_a, "b_only_correct": only_b, "p_value": _r(p_value)}


def _validate(predictions: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    y = np.asarray(predictions.get("y_true", []), dtype=np.int8)
    if y.size == 0 or not np.isin(y, (0, 1)).all():
        raise ValueError("y_true must be a non-empty list of 0/1 labels.")
    probs: Dict[str, np.ndarray] = {}
    for name, entry in predictions.get("models", {}).items():
        p = np.asarray(entry.get("p_pos", []), dtype=float)
        if p.shape != y.shape:
            raise ValueError(f"Model '{name}' has {p.size} probabilities for {y.size} labels.")
        if not np.isfinite(p).all() or p.min() < 0.0 or p.max() > 1.0:
            raise ValueError(f"Model '{name}' has probabilities outside [0, 1].")
        probs[name] = p
    if not probs:
        raise ValueError("No model predictions found.")
    return y, probs


def compute_evaluation_stats(
    predictions: Dict[str, Any],
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Bootstrap CIs, AUC, calibration, confusion matrices, and paired model comparisons."""
    y, probs = _validate(predictions)
    n = int(y.size)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    y_boot = y[idx]
    n_auc = min(n_boot, 500)

    models_out: Dict[str, Any] = {}
    boot_scores: Dict[str, Dict[str, np.ndarray]] = {}
    correct: Dict[str, np.ndarray] = {}

    for name, p in probs.items():
        pred = (p >= 0.5).astype(np.int8)
        correct[name] = pred == y
        point = macro_scores(*_counts(y, pred))
        boot = macro_scores(*_counts(y_boot, pred[idx]))
        boot_scores[name] = boot

        entry: Dict[str, Any] = {"label": MODEL_LABELS.get(name, name)}
        for metric in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
            lo, hi = np.percentile(boot[metric], [2.5, 97.5])
            entry[metric] = {"value": _r(point[metric]), "ci": [_r(lo), _r(hi)]}
        w_lo, w_hi = wilson_interval(int(correct[name].sum()), n)
        entry["accuracy"]["wilson_ci"] = [_r(w_lo), _r(w_hi)]

        auc_point = float(roc_auc_score(y, p))
        auc_boot = [
            float(roc_auc_score(y_boot[b], p[idx[b]]))
            for b in range(n_auc)
            if 0 < int(y_boot[b].sum()) < n
        ]
        if auc_boot:
            a_lo, a_hi = np.percentile(auc_boot, [2.5, 97.5])
        else:
            a_lo = a_hi = auc_point
        entry["roc_auc"] = {"value": _r(auc_point), "ci": [_r(a_lo), _r(a_hi)]}
        entry.update(calibration(y, p))

        tp, fp, fn, tn = (int(v) for v in _counts(y, pred))
        entry["confusion"] = {"tn": tn, "fp": fp, "fn": fn, "tp": tp}
        models_out[name] = entry

    pairwise: List[Dict[str, Any]] = []
    for a, b in PAIRS:
        if a not in probs or b not in probs:
            continue
        acc_diff_boot = boot_scores[a]["accuracy"] - boot_scores[b]["accuracy"]
        f1_diff_boot = boot_scores[a]["macro_f1"] - boot_scores[b]["macro_f1"]
        acc_lo, acc_hi = np.percentile(acc_diff_boot, [2.5, 97.5])
        f1_lo, f1_hi = np.percentile(f1_diff_boot, [2.5, 97.5])
        pairwise.append({
            "a": a,
            "b": b,
            "accuracy_diff": {
                "value": _r(models_out[a]["accuracy"]["value"] - models_out[b]["accuracy"]["value"]),
                "ci": [_r(acc_lo), _r(acc_hi)],
            },
            "macro_f1_diff": {
                "value": _r(models_out[a]["macro_f1"]["value"] - models_out[b]["macro_f1"]["value"]),
                "ci": [_r(f1_lo), _r(f1_hi)],
            },
            "mcnemar": mcnemar_exact(correct[a], correct[b]),
        })

    n_pos = int(y.sum())
    return {
        "n_test": n,
        "n_bootstrap": n_boot,
        "n_bootstrap_auc": n_auc,
        "seed": seed,
        "class_balance": {"negative": n - n_pos, "positive": n_pos},
        "models": models_out,
        "pairwise": pairwise,
    }


def main(predictions_path: str = PREDICTIONS_PATH, output_path: str = STATS_PATH) -> None:
    with open(predictions_path, "r", encoding="utf-8") as f:
        predictions = json.load(f)
    stats = compute_evaluation_stats(predictions)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"Wrote {output_path} for {stats['n_test']} test reviews and {len(stats['models'])} models.")


if __name__ == "__main__":
    main()
