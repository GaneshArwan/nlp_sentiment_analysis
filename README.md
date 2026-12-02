# E-Commerce Sentiment Classification & Complaint Triage

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ecommerce-sentiment-triage.streamlit.app/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GaneshArwan/nlp_sentiment_analysis/blob/main/notebooks/nlp_sentiment_pipeline.ipynb)

Benchmarking TF-IDF linear and probabilistic baselines against fine-tuned DistilBERT (`distilbert-base-uncased`) on Amazon product reviews, paired with Latent Dirichlet Allocation (LDA) topic discovery on negative reviews and a live Streamlit dashboard.

## Problem & Motivation

Bag-of-words models lose context on negation and multi-word sentiment reversals unless negation terms and bigrams are preserved explicitly. Separately, knowing a review is negative does not tell a product or support team what broke. This pipeline splits the problem into:

1. **Sentiment classification** — compares TF-IDF (`ngram_range=(1, 2)`, negation words retained) + Logistic Regression and Multinomial Naive Bayes against fine-tuned DistilBERT (`epochs=3`, selected on a disjoint validation split).
2. **Complaint topic discovery** — fits 5-topic LDA on negative training reviews (`label == 0`), filtering contraction fragments (`dont`, `isnt`, `does`) left by apostrophe stripping.

## Dataset

- **Source:** HuggingFace Hub (`fancyzhx/amazon_polarity`, seed `42`)
- **Disjoint splits (`DataConfig` defaults):**
  - Training: `2,000` reviews
  - Validation: `500` reviews (drawn from shuffled train rows after the first `2,000` — zero overlap)
  - Held-out test: `2,000` reviews (`1,018` positive / `50.90%`, `982` negative / `49.10%`), touched once after model selection
- **Text cleaning (`src/data_loader.py`):** Strips HTML tags, removes digits and punctuation, lowercases, and collapses whitespace.

## Results Summary (`N=2,000` Held-Out Test Split)

All models scored the exact same `2,000` test reviews. Confidence intervals come from `2,000` paired bootstrap resamples (`500` for ROC-AUC), and model pairs are tested with McNemar's exact test (`evaluation_stats.json`).

| Model | Accuracy `[95% CI]` | Macro F1 `[95% CI]` | ROC-AUC `[95% CI]` | Brier | ECE |
|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | `0.811 [0.793, 0.828]` | `0.811 [0.793, 0.828]` | `0.886 [0.871, 0.900]` | `0.164` | `0.159` |
| TF-IDF + Multinomial Naive Bayes | `0.797 [0.778, 0.813]` | `0.796 [0.778, 0.813]` | `0.876 [0.862, 0.891]` | `0.166` | `0.141` |
| **DistilBERT (`distilbert-base-uncased`)** | **`0.881 [0.867, 0.895]`** | **`0.881 [0.866, 0.895]`** | **`0.953 [0.944, 0.962]`** | **`0.097`** | **`0.082`** |

![Model Evaluation Comparison](accuracy_chart.png)

### Key Analytical Findings

1. **Paired significance over baselines:** DistilBERT improved accuracy and macro F1 by **+7.05 percentage points** (`95% CI [+5.25, +8.85] pp`) over TF-IDF + Logistic Regression, reducing error rate by **37.3%** (`18.9%` to `11.85%`; McNemar exact `p < 0.0001`, `243` vs. `102` discordant wins), and by **+8.50 pp** (`p < 0.0001`, `271` vs. `101`) over Multinomial Naive Bayes.
2. **Ranking & calibration:** DistilBERT reaches `0.953` ROC-AUC and `0.097` Brier score, though 1,741 of 2,000 predictions fall into the `[0.95, 1.0]` confidence bin (`98.8%` mean confidence vs. `93.1%` observed accuracy), showing mild multi-epoch overconfidence (`ECE = 0.082`).
3. **Fairer baseline features:** Retaining negation terms (`not`, `no`, `never`, `but`) and bigrams kept TF-IDF + Logistic Regression balanced across classes (`0.808` negative recall vs. `0.814` positive recall) and statistically ahead of Multinomial Naive Bayes (`+1.45 pp`, McNemar `p = 0.0447`).
4. **Negative-review topics (`k=5` LDA):** Filtering contraction fragments removed tokens like `dont` and `isnt`, surfacing hardware/lighting (`light`, `lamp`, `bulb`), furniture (`bed`, `leg`), film (`movie`, `film`, `actors`), and books (`book`, `read`).

![Heuristic Baseline Class-Level Breakdown](class_metrics_chart.png)

## Quick Start

**Live Dashboard:** [https://ecommerce-sentiment-triage.streamlit.app/](https://ecommerce-sentiment-triage.streamlit.app/)

The dashboard includes interactive Altair CI charts, paired McNemar & calibration diagnostics, LDA topic tags, downloadable `report.pdf`, and live review scoring powered by a NumPy-only TF-IDF + Logistic Regression scorer (`src/lr_inference.py`, `lr_model.json`).

### 1. Run the Dashboard Locally (Lightweight)

```bash
pip install -r requirements.txt
streamlit run app.py
```

### 2. Run via Docker

```bash
docker build -t nlp-sentiment-dashboard .
docker run -p 8501:8501 nlp-sentiment-dashboard
```

### 3. Re-Run Full Training, Paired Stats & Report Generation (Local or Google Colab)

Training dependencies (`torch`, `transformers`, `datasets`, `scikit-learn`, `scipy`, `reportlab`) are separated into `requirements-pipeline.txt` so dashboard deployments stay small.

```bash
pip install -r requirements-pipeline.txt
python src/baseline_models.py
python src/transformer_finetune.py
python src/evaluation_stats.py
python src/report_generator.py
```

Or run end-to-end on a T4 GPU in [notebooks/nlp_sentiment_pipeline.ipynb](notebooks/nlp_sentiment_pipeline.ipynb) using the **Open in Colab** badge above.

### 4. Run Offline Tests & Security Checks

```bash
pytest -v
bandit -r src/ app.py -ll
```

## Project Structure

```text
.
├── app.py                              # Streamlit dashboard (Results, Reliability, Topics, Try it, Method)
├── .streamlit/config.toml              # Light theme matching report palette
├── requirements.txt                    # Lightweight runtime deps (Streamlit Cloud & Docker)
├── requirements-pipeline.txt           # Full training, stats, and PDF report deps
├── Dockerfile                          # Non-root container for Streamlit dashboard
├── notebooks/
│   └── nlp_sentiment_pipeline.ipynb    # Reproducible Google Colab pipeline notebook
├── src/
│   ├── data_loader.py                  # Disjoint train/val/test HuggingFace loader + DataConfig
│   ├── baseline_models.py              # Negation-aware TF-IDF + LR/NB, LDA, lr_model.json export
│   ├── transformer_finetune.py         # 3-epoch DistilBERT Trainer (val selection, single test pass)
│   ├── evaluation_stats.py             # Paired bootstrap CIs, Wilson CI, McNemar, ROC-AUC, Brier, ECE
│   ├── lr_inference.py                 # NumPy-only scorer for live dashboard inference
│   └── report_generator.py             # Dynamic 3-page Model QA PDF & chart generator
├── tests/
│   └── test_pipeline.py                # 92 offline deterministic pytest unit tests
├── baseline_metrics.json               # Saved baseline & per-class evaluation metrics
├── transformer_metrics.json            # Saved DistilBERT evaluation metrics
├── test_predictions.json               # Persisted test probabilities (lr, nb, distilbert)
├── evaluation_stats.json               # Paired bootstrap CIs, McNemar, calibration, confusion counts
├── lr_model.json                       # Exported TF-IDF + LR weights for dependency-light scoring
├── lda_topics.json                     # Extracted LDA negative-review topic terms
├── accuracy_chart.png                  # Overall model comparison chart (300 DPI)
├── class_metrics_chart.png             # Baseline per-class P/R/F1 breakdown chart
└── report.pdf                          # 3-page Model QA PDF report
```

## Limitations & Next Steps

- **Sample size (`N=2,000` test):** 95% intervals span `~2.9–3.5 pp`; scaling evaluation to `>=10,000` reviews shrinks uncertainty further.
- **Calibration:** DistilBERT probabilities are slightly overconfident in the `[0.95, 1.0]` bin (`ECE = 0.082`); temperature scaling on the validation split would calibrate probabilities without changing accuracy.
- **Fixed `k=5` LDA & single domain:** Topic count was not tuned via coherence curves, and domain shift outside Amazon product reviews is untested.
- **Inference trade-off:** Live scoring in `app.py` uses TF-IDF + LR so the free-tier container avoids installing PyTorch; DistilBERT scored `45.6 rev/s` on CPU in batch evaluation.
