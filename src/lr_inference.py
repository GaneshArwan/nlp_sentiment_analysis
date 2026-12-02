"""Dependency-light TF-IDF + Logistic Regression scoring from an exported JSON model.

Reproduces scikit-learn's TfidfVectorizer + LogisticRegression output with numpy and
the standard library only, so the dashboard does not need scikit-learn or pickle.
"""

import json
import math
import re
from collections import Counter
from functools import lru_cache
from typing import Any, Dict, List, Tuple

import numpy as np

MAX_CHARS = 2000
_TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")


def clean_text(text: Any) -> str:
    """Mirror of data_loader.clean_text (kept in sync by a unit test)."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = text.lower()
    return re.sub(r'\s+', ' ', text).strip()


@lru_cache(maxsize=2)
def load_lr_model(path: str) -> Dict[str, Any]:
    """Load and validate an exported model; returns arrays ready for scoring."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    required = ("vocab", "idf", "coef", "intercept", "stop_words", "ngram_max")
    missing = [k for k in required if k not in raw]
    if missing:
        raise ValueError(f"Model file is missing keys: {missing}")
    size = len(raw["vocab"])
    if len(raw["idf"]) != size or len(raw["coef"]) != size:
        raise ValueError("Model vocab, idf, and coef lengths do not match.")
    return {
        "vocab": {str(k): int(v) for k, v in raw["vocab"].items()},
        "idf": np.asarray(raw["idf"], dtype=float),
        "coef": np.asarray(raw["coef"], dtype=float),
        "intercept": float(raw["intercept"]),
        "stop_words": frozenset(raw["stop_words"]),
        "ngram_max": int(raw["ngram_max"]),
    }


def _terms(text: str, stop_words: frozenset, ngram_max: int) -> List[str]:
    tokens = [t for t in _TOKEN_RE.findall(clean_text(text)) if t not in stop_words]
    terms = list(tokens)
    for n in range(2, ngram_max + 1):
        terms.extend(" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1))
    return terms


def score_review(text: str, model: Dict[str, Any], top_k: int = 6) -> Dict[str, Any]:
    """Return the positive-class probability and the terms that moved the score most."""
    text = text[:MAX_CHARS] if isinstance(text, str) else ""
    vocab = model["vocab"]
    counts = Counter(t for t in _terms(text, model["stop_words"], model["ngram_max"]) if t in vocab)

    if not counts:
        z = max(min(model["intercept"], 50.0), -50.0)
        return {"p_pos": 1.0 / (1.0 + math.exp(-z)), "known_terms": 0, "positive": [], "negative": []}

    indices = np.array([vocab[t] for t in counts], dtype=int)
    tf = np.array(list(counts.values()), dtype=float)
    weights = tf * model["idf"][indices]
    norm = float(np.linalg.norm(weights))
    weights = weights / norm if norm > 0 else weights
    contributions = weights * model["coef"][indices]
    z = float(contributions.sum() + model["intercept"])
    z = max(min(z, 50.0), -50.0)

    ranked: List[Tuple[str, float]] = sorted(zip(counts.keys(), contributions.tolist()), key=lambda kv: kv[1])
    return {
        "p_pos": 1.0 / (1.0 + math.exp(-z)),
        "known_terms": int(len(counts)),
        "positive": [(t, c) for t, c in reversed(ranked) if c > 0][:top_k],
        "negative": [(t, c) for t, c in ranked if c < 0][:top_k],
    }
