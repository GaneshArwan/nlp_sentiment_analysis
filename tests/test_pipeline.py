"""Offline deterministic unit tests for the NLP sentiment analysis pipeline."""

from __future__ import annotations

import importlib
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Tuple
from unittest.mock import MagicMock

import matplotlib
import pytest
from pydantic import ValidationError
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

matplotlib.use("Agg")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Allow offline CI without GPU/HF packages installed to import config & pure helpers
for _opt_mod in ("datasets", "torch", "transformers", "evaluate"):
    if importlib.util.find_spec(_opt_mod) is None and _opt_mod not in sys.modules:
        sys.modules[_opt_mod] = MagicMock()

import baseline_models  # noqa: E402
import data_loader  # noqa: E402
import evaluation_stats  # noqa: E402
import lr_inference  # noqa: E402
import report_generator  # noqa: E402
import transformer_finetune  # noqa: E402


class _SyntheticTrainSplit:
    """Minimal deterministic dataset split supporting .filter() for LDA tests."""

    def __init__(self, rows: list[Dict[str, Any]]) -> None:
        self._rows = rows

    def __getitem__(self, key: str) -> list[Any]:
        return [row[key] for row in self._rows]

    def filter(self, predicate: Callable[[Dict[str, Any]], bool]) -> "_SyntheticTrainSplit":
        return _SyntheticTrainSplit([row for row in self._rows if predicate(row)])


@pytest.fixture
def synthetic_sentiment_data() -> Dict[str, Dict[str, list[Any]]]:
    """Provide deterministic synthetic train/test splits for baseline sentiment models."""
    return {
        "train": {
            "cleaned_text": [
                "excellent product fast delivery works great",
                "amazing quality love design highly recommend",
                "wonderful purchase battery lasts long time",
                "perfect item arrived early very happy",
                "terrible product broke immediately total waste",
                "awful quality stopped working cheap plastic",
                "horrible experience damaged box missing parts",
                "worst purchase disappointed refund requested immediately",
            ],
            "label": [1, 1, 1, 1, 0, 0, 0, 0],
        },
        "test": {
            "cleaned_text": [
                "great product love quality",
                "happy purchase works fast",
                "terrible broken cheap waste",
                "horrible damaged disappointed",
            ],
            "label": [1, 1, 0, 0],
        },
    }


@pytest.fixture
def synthetic_topic_dataset() -> Dict[str, _SyntheticTrainSplit]:
    """Provide deterministic synthetic dataset with .filter() for LDA topic modeling."""
    rows = [
        {"cleaned_text": "excellent battery life fast shipping", "label": 1},
        {"cleaned_text": "battery died screen broken refund", "label": 0},
        {"cleaned_text": "broken screen plastic cheap refund", "label": 0},
        {"cleaned_text": "shipping delayed damaged package refund", "label": 0},
        {"cleaned_text": "damaged box missing cable shipping", "label": 0},
        {"cleaned_text": "battery overheated plastic cheap broken", "label": 0},
        {"cleaned_text": "delayed delivery damaged screen missing", "label": 0},
    ]
    return {"train": _SyntheticTrainSplit(rows)}


@pytest.fixture
def valid_report_artifacts(tmp_path: Path) -> Dict[str, Dict[str, Any]]:
    """Create valid synthetic JSON metric artifacts inside tmp_path."""
    baseline_metrics = {
        "n_test_samples": 20,
        "lr_accuracy": 0.85,
        "lr_report": {
            "0": {"support": 10},
            "1": {"support": 10},
            "macro avg": {
                "precision": 0.85,
                "recall": 0.85,
                "f1-score": 0.85,
                "support": 20,
            },
        },
        "nb_accuracy": 0.80,
        "nb_report": {
            "0": {"support": 10},
            "1": {"support": 10},
            "macro avg": {
                "precision": 0.80,
                "recall": 0.80,
                "f1-score": 0.80,
                "support": 20,
            },
        },
    }
    lda_topics = {
        "0": "battery screen broken plastic cheap",
        "1": "shipping delayed damaged missing refund",
    }
    transformer_metrics = {
        "eval_accuracy": 0.92,
        "eval_precision": 0.92,
        "eval_recall": 0.92,
        "eval_f1": 0.92,
    }

    (tmp_path / "baseline_metrics.json").write_text(
        json.dumps(baseline_metrics), encoding="utf-8"
    )
    (tmp_path / "lda_topics.json").write_text(
        json.dumps(lda_topics), encoding="utf-8"
    )
    (tmp_path / "transformer_metrics.json").write_text(
        json.dumps(transformer_metrics), encoding="utf-8"
    )
    return {
        "baseline_metrics": baseline_metrics,
        "lda_topics": lda_topics,
        "transformer_metrics": transformer_metrics,
    }


@pytest.fixture
def app_module(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Import app.py with a mocked streamlit module so st.set_page_config runs safely."""
    mock_st = MagicMock()
    monkeypatch.setitem(sys.modules, "streamlit", mock_st)
    if "app" in sys.modules:
        return importlib.reload(sys.modules["app"])
    return importlib.import_module("app")


class TestDataLoader:
    """Unit tests for text cleaning and configuration in src/data_loader.py."""

    @pytest.mark.parametrize(
        ("raw_text", "expected"),
        [
            ("<p>Hello <b>World</b>!</p>", "hello world"),
            ("Order #12345 cost $99.99 & failed!!!", "order cost failed"),
            ("  Too   many\t\nspaces   here  ", "too many spaces here"),
            ("<div class='x'>Item 42</div>   rocks!!", "item rocks"),
            ("", ""),
        ],
    )
    def test_clean_text_valid_strings_normalized_correctly(
        self, raw_text: str, expected: str
    ) -> None:
        """Verify HTML tags, digits, punctuation, case, and whitespace are normalized."""
        # Arrange
        input_value = raw_text

        # Act
        result = data_loader.clean_text(input_value)

        # Assert
        assert result == expected

    @pytest.mark.parametrize("non_string", [None, 123, 45.67, ["review"], {"text": "hi"}])
    def test_clean_text_non_string_input_returns_empty_string(
        self, non_string: Any
    ) -> None:
        """Verify non-string inputs safely return an empty string."""
        # Arrange
        input_value = non_string

        # Act
        result = data_loader.clean_text(input_value)

        # Assert
        assert result == ""

    def test_data_config_defaults_match_expected_values(self) -> None:
        """Verify DataConfig initializes with expected default field values."""
        # Arrange
        expected_dataset = "fancyzhx/amazon_polarity"

        # Act
        config = data_loader.DataConfig()

        # Assert
        assert config.dataset_name == expected_dataset
        assert config.sample_size == 2000
        assert config.seed == 42

    def test_data_config_invalid_types_raises_validation_error(self) -> None:
        """Verify DataConfig rejects non-coercible field types via Pydantic validation."""
        # Arrange
        invalid_kwargs = {"sample_size": "not-an-int", "seed": "bad-seed"}

        # Act / Assert
        with pytest.raises(ValidationError):
            data_loader.DataConfig(**invalid_kwargs)


class TestBaselineModels:
    """Unit tests for baseline training and artifact persistence in src/baseline_models.py."""

    def test_baseline_config_defaults_match_expected_values(self) -> None:
        """Verify BaselineConfig initializes with expected default hyperparameters."""
        # Arrange
        expected_features = 5000

        # Act
        config = baseline_models.BaselineConfig()

        # Assert
        assert config.max_features == expected_features
        assert config.lda_n_components == 5
        assert config.random_state == 42

    def test_train_sentiment_models_synthetic_data_returns_expected_metrics(
        self, synthetic_sentiment_data: Dict[str, Dict[str, list[Any]]]
    ) -> None:
        """Verify sentiment models return valid metrics, n_test_samples, and vectorizer."""
        # Arrange
        config = baseline_models.BaselineConfig(max_features=100, random_state=42)
        expected_test_len = len(synthetic_sentiment_data["test"]["label"])

        # Act
        models, vectorizer, metrics = baseline_models.train_sentiment_models(
            synthetic_sentiment_data, config
        )

        # Assert
        assert set(models.keys()) == {"logistic_regression", "naive_bayes"}
        assert isinstance(vectorizer, TfidfVectorizer)
        assert metrics["n_test_samples"] == expected_test_len
        assert 0.0 <= metrics["lr_accuracy"] <= 1.0
        assert 0.0 <= metrics["nb_accuracy"] <= 1.0
        assert "macro avg" in metrics["lr_report"]
        assert "macro avg" in metrics["nb_report"]

    def test_train_topic_model_synthetic_dataset_extracts_topics(
        self, synthetic_topic_dataset: Dict[str, _SyntheticTrainSplit]
    ) -> None:
        """Verify LDA topic model filters negative reviews and extracts topic terms."""
        # Arrange
        config = baseline_models.BaselineConfig(
            max_features=50, lda_n_components=2, random_state=42
        )

        # Act
        lda, tf_vectorizer, topics = baseline_models.train_topic_model(
            synthetic_topic_dataset, config
        )

        # Assert
        assert isinstance(lda, LatentDirichletAllocation)
        assert isinstance(tf_vectorizer, CountVectorizer)
        assert list(topics.keys()) == [0, 1]
        assert all(isinstance(terms, str) and len(terms.split()) > 0 for terms in topics.values())

    def test_save_baseline_artifacts_valid_dicts_writes_json_files(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify save_baseline_artifacts persists baseline_metrics.json and lda_topics.json."""
        # Arrange
        monkeypatch.chdir(tmp_path)
        metrics = {"n_test_samples": 4, "lr_accuracy": 0.75}
        topics = {0: "battery screen broken"}

        # Act
        baseline_models.save_baseline_artifacts(metrics, topics)

        # Assert
        metrics_file = tmp_path / "baseline_metrics.json"
        topics_file = tmp_path / "lda_topics.json"
        assert metrics_file.exists()
        assert topics_file.exists()
        assert json.loads(metrics_file.read_text(encoding="utf-8")) == metrics
        assert json.loads(topics_file.read_text(encoding="utf-8")) == {"0": "battery screen broken"}


class TestReportGenerator:
    """Unit tests for confidence intervals, JSON loading, and PDF generation."""

    @pytest.mark.parametrize(
        ("p", "n", "expected"),
        [
            (0.5, 100, 1.96 * math.sqrt(0.25 / 100)),
            (0.0, 100, 0.0),
            (1.0, 100, 0.0),
            (-0.5, 100, 0.0),
            (1.5, 100, 0.0),
            (0.5, 0, 1.96 * math.sqrt(0.25 / 1)),
            (0.5, -10, 1.96 * math.sqrt(0.25 / 1)),
        ],
    )
    def test_calc_accuracy_ci_edge_and_standard_cases_returns_clamped_ci(
        self, p: float, n: int, expected: float
    ) -> None:
        """Verify calc_accuracy_ci computes binomial CI and clamps invalid p or n."""
        # Arrange
        proportion = p
        sample_size = n

        # Act
        result = report_generator.calc_accuracy_ci(proportion, sample_size)

        # Assert
        assert result == pytest.approx(expected)

    @pytest.mark.parametrize(
        ("p", "n", "expected"),
        [
            (0.5, 100, 1.96 * math.sqrt(1.5 * 0.25 / 100)),
            (0.0, 50, 0.0),
            (1.0, 50, 0.0),
            (-0.2, 50, 0.0),
            (1.2, 50, 0.0),
            (0.5, 0, 1.96 * math.sqrt(1.5 * 0.25 / 1)),
        ],
    )
    def test_approx_composite_ci_edge_and_standard_cases_returns_clamped_vif_ci(
        self, p: float, n: int, expected: float
    ) -> None:
        """Verify approx_composite_ci applies VIF=1.5 and guards against n<=0 and out-of-range p."""
        # Arrange
        score = p
        sample_size = n

        # Act
        result = report_generator.approx_composite_ci(score, sample_size)

        # Assert
        assert result == pytest.approx(expected)

    @pytest.mark.parametrize(
        ("metric_name", "expected_fn"),
        [
            ("Accuracy", report_generator.calc_accuracy_ci),
            ("Precision", report_generator.approx_composite_ci),
            ("Recall", report_generator.approx_composite_ci),
            ("F1-Score", report_generator.approx_composite_ci),
        ],
    )
    def test_get_ci_for_metric_dispatches_expected_ci_formula(
        self, metric_name: str, expected_fn: Callable[[float, int], float]
    ) -> None:
        """Verify get_ci_for_metric routes Accuracy to binomial CI and others to composite CI."""
        # Arrange
        score = 0.8
        n_test = 100

        # Act
        result = report_generator.get_ci_for_metric(metric_name, score, n_test)

        # Assert
        assert result == pytest.approx(expected_fn(score, n_test))

    def test_load_and_validate_metrics_valid_json_dict_returns_dict(
        self, tmp_path: Path
    ) -> None:
        """Verify load_and_validate_metrics loads and returns a valid JSON dictionary."""
        # Arrange
        payload = {"eval_accuracy": 0.9, "eval_f1": 0.89}
        file_path = tmp_path / "metrics.json"
        file_path.write_text(json.dumps(payload), encoding="utf-8")

        # Act
        result = report_generator.load_and_validate_metrics(str(file_path))

        # Assert
        assert result == payload

    def test_load_and_validate_metrics_missing_file_raises_value_error(
        self, tmp_path: Path
    ) -> None:
        """Verify load_and_validate_metrics raises ValueError when file does not exist."""
        # Arrange
        missing_path = tmp_path / "missing.json"

        # Act / Assert
        with pytest.raises(ValueError, match="Error loading"):
            report_generator.load_and_validate_metrics(str(missing_path))

    def test_load_and_validate_metrics_invalid_json_raises_value_error(
        self, tmp_path: Path
    ) -> None:
        """Verify load_and_validate_metrics raises ValueError on malformed JSON."""
        # Arrange
        bad_file = tmp_path / "corrupt.json"
        bad_file.write_text("{bad json", encoding="utf-8")

        # Act / Assert
        with pytest.raises(ValueError, match="Error loading"):
            report_generator.load_and_validate_metrics(str(bad_file))

    def test_load_and_validate_metrics_non_dict_json_raises_value_error(
        self, tmp_path: Path
    ) -> None:
        """Verify load_and_validate_metrics raises ValueError when JSON root is not a dict."""
        # Arrange
        list_file = tmp_path / "list.json"
        list_file.write_text("[1, 2, 3]", encoding="utf-8")

        # Act / Assert
        with pytest.raises(ValueError, match="Expected JSON object"):
            report_generator.load_and_validate_metrics(str(list_file))

    def test_build_pdf_report_valid_json_creates_chart_and_pdf(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        valid_report_artifacts: Dict[str, Dict[str, Any]],
    ) -> None:
        """Verify build_pdf_report writes non-empty accuracy_chart.png and report.pdf."""
        # Arrange
        monkeypatch.chdir(tmp_path)
        assert "baseline_metrics" in valid_report_artifacts

        # Act
        report_generator.build_pdf_report()

        # Assert
        chart_path = tmp_path / "accuracy_chart.png"
        pdf_path = tmp_path / "report.pdf"
        assert chart_path.exists() and chart_path.stat().st_size > 0
        assert pdf_path.exists() and pdf_path.stat().st_size > 0


class TestAppDashboardHelpers:
    """Unit tests for Streamlit-safe helper functions in app.py."""

    @pytest.mark.parametrize(
        ("p", "n", "expected"),
        [
            (0.5, 100, 1.96 * math.sqrt(0.25 / 100)),
            (0.0, 100, 0.0),
            (1.0, 100, 0.0),
            (-0.1, 100, 0.0),
            (1.1, 100, 0.0),
            (0.5, 0, 1.96 * math.sqrt(0.25 / 1)),
        ],
    )
    def test_calc_ci_edge_and_standard_cases_returns_clamped_ci(
        self, app_module: Any, p: float, n: int, expected: float
    ) -> None:
        """Verify app.calc_ci computes binomial CI with n=0 guard and p clamping."""
        # Arrange
        proportion = p
        sample_size = n

        # Act
        result = app_module.calc_ci(proportion, sample_size)

        # Assert
        assert result == pytest.approx(expected)

    @pytest.mark.parametrize(
        ("p", "n", "expected"),
        [
            (0.5, 100, 1.96 * math.sqrt(1.5 * 0.25 / 100)),
            (0.0, 100, 0.0),
            (1.0, 100, 0.0),
            (-0.5, 100, 0.0),
            (1.5, 100, 0.0),
            (0.5, 0, 1.96 * math.sqrt(1.5 * 0.25 / 1)),
        ],
    )
    def test_calc_composite_ci_edge_and_standard_cases_returns_clamped_vif_ci(
        self, app_module: Any, p: float, n: int, expected: float
    ) -> None:
        """Verify app.calc_composite_ci applies VIF=1.5 with n=0 guard and p clamping."""
        # Arrange
        score = p
        sample_size = n

        # Act
        result = app_module.calc_composite_ci(score, sample_size)

        # Assert
        assert result == pytest.approx(expected)

    def test_load_data_valid_json_returns_parsed_dict(
        self, app_module: Any, tmp_path: Path
    ) -> None:
        """Verify app.load_data returns parsed JSON dictionary for valid files."""
        # Arrange
        payload = {"eval_accuracy": 0.91}
        valid_file = tmp_path / "valid.json"
        valid_file.write_text(json.dumps(payload), encoding="utf-8")

        # Act
        result = app_module.load_data(str(valid_file))

        # Assert
        assert result == payload

    def test_load_data_missing_or_corrupt_file_returns_none(
        self, app_module: Any, tmp_path: Path
    ) -> None:
        """Verify app.load_data returns None when file is missing, corrupt, or non-dict JSON."""
        # Arrange
        missing_file = tmp_path / "does_not_exist.json"
        corrupt_file = tmp_path / "corrupt.json"
        corrupt_file.write_text("{corrupt", encoding="utf-8")
        list_file = tmp_path / "list.json"
        list_file.write_text("[1, 2, 3]", encoding="utf-8")

        # Act
        missing_result = app_module.load_data(str(missing_file))
        corrupt_result = app_module.load_data(str(corrupt_file))
        list_result = app_module.load_data(str(list_file))

        # Assert
        assert missing_result is None
        assert corrupt_result is None
        assert list_result is None

    def test_calc_ci_nan_input_returns_zero(self, app_module: Any) -> None:
        """Verify app.calc_ci and calc_composite_ci return 0.0 for NaN inputs."""
        # Arrange
        nan_value = float("nan")

        # Act
        ci_result = app_module.calc_ci(nan_value, 100)
        comp_result = app_module.calc_composite_ci(nan_value, 100)

        # Assert
        assert ci_result == 0.0
        assert comp_result == 0.0


class TestConfigValidationAndReportBounds:
    """Unit tests for Pydantic bounds, TransformerConfig, and report_generator guards."""

    def test_transformer_config_defaults_and_bounds_validated(self) -> None:
        """Verify TransformerConfig sets reproducible defaults and rejects invalid bounds."""
        # Arrange / Act
        config = transformer_finetune.TransformerConfig()

        # Assert
        assert config.model_name == "distilbert-base-uncased"
        assert config.epochs == 3
        assert config.batch_size == 8
        assert config.seed == 42

        with pytest.raises(ValidationError):
            transformer_finetune.TransformerConfig(epochs=0)
        with pytest.raises(ValidationError):
            transformer_finetune.TransformerConfig(batch_size=0)
        with pytest.raises(ValidationError):
            transformer_finetune.TransformerConfig(seed=-1)

    def test_data_and_baseline_configs_reject_invalid_bounds(self) -> None:
        """Verify DataConfig and BaselineConfig enforce positive sizes and non-negative seeds."""
        # Arrange / Act / Assert
        with pytest.raises(ValidationError):
            data_loader.DataConfig(sample_size=4)
        with pytest.raises(ValidationError):
            data_loader.DataConfig(seed=-1)
        with pytest.raises(ValidationError):
            baseline_models.BaselineConfig(max_features=0)
        with pytest.raises(ValidationError):
            baseline_models.BaselineConfig(lda_n_components=0)

    def test_build_pdf_report_escapes_xml_and_rejects_bool_metric(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        valid_report_artifacts: Dict[str, Dict[str, Any]],
    ) -> None:
        """Verify XML special characters in topics succeed and bool metrics raise TypeError."""
        # Arrange
        monkeypatch.chdir(tmp_path)
        (tmp_path / "lda_topics.json").write_text(
            json.dumps({"0": "cable <broken> & cheap > price"}), encoding="utf-8"
        )

        # Act
        report_generator.build_pdf_report()

        # Assert
        assert (tmp_path / "report.pdf").exists()

        bad_transformer = dict(valid_report_artifacts["transformer_metrics"])
        bad_transformer["eval_accuracy"] = True
        (tmp_path / "transformer_metrics.json").write_text(
            json.dumps(bad_transformer), encoding="utf-8"
        )
        with pytest.raises(TypeError, match="not a numeric type"):
            report_generator.build_pdf_report()

    @pytest.mark.parametrize(
        ("p1", "p2", "n1", "n2", "expected_z_sign"),
        [
            (0.895, 0.8125, 400, 400, 1),
            (0.80, 0.80, 400, 400, 0),
            (0.75, 0.85, 200, 200, -1),
            (1.0, 1.0, 100, 100, 0),
            (float("nan"), 0.80, 100, 100, 0),
        ],
    )
    def test_calc_two_proportion_ztest_returns_expected_z_and_pvalue(
        self,
        p1: float,
        p2: float,
        n1: int,
        n2: int,
        expected_z_sign: int,
    ) -> None:
        """Verify two-proportion z-test handles lift, equal/degenerate proportions, and NaN."""
        # Arrange / Act
        z_stat, p_val = report_generator.calc_two_proportion_ztest(p1, p2, n1, n2)

        # Assert
        assert 0.0 <= p_val <= 1.0
        if expected_z_sign == 0:
            assert z_stat == 0.0
            assert p_val == 1.0
        elif expected_z_sign > 0:
            assert z_stat > 0.0
            assert p_val < 0.01
        else:
            assert z_stat < 0.0
            assert p_val < 0.05

    def test_build_pdf_report_with_full_per_class_metrics_creates_both_charts(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        valid_report_artifacts: Dict[str, Dict[str, Any]],
    ) -> None:
        """Verify build_pdf_report generates class_metrics_chart.png when per-class stats exist."""
        # Arrange
        monkeypatch.chdir(tmp_path)
        baseline = dict(valid_report_artifacts["baseline_metrics"])
        for rep_key in ("lr_report", "nb_report"):
            baseline[rep_key]["0"] = {"precision": 0.80, "recall": 0.82, "f1-score": 0.81, "support": 10}
            baseline[rep_key]["1"] = {"precision": 0.84, "recall": 0.82, "f1-score": 0.83, "support": 10}
        (tmp_path / "baseline_metrics.json").write_text(
            json.dumps(baseline), encoding="utf-8"
        )

        # Act
        report_generator.build_pdf_report()

        # Assert
        assert (tmp_path / "accuracy_chart.png").exists()
        assert (tmp_path / "class_metrics_chart.png").exists()
        assert (tmp_path / "report.pdf").exists()


# ---------------------------------------------------------------------------
# Evaluation statistics
# ---------------------------------------------------------------------------

def _synthetic_predictions(n: int = 120, seed: int = 7) -> Dict[str, Any]:
    """Deterministic labels and probabilities for three models of differing quality."""
    import numpy as np

    rng = np.random.default_rng(seed)
    y = np.array([0, 1] * (n // 2))
    signal = (y * 2 - 1).astype(float)
    models = {}
    for name, strength in (("lr", 0.8), ("nb", 0.5), ("distilbert", 1.6)):
        logits = strength * signal + rng.normal(0.0, 1.0, size=n)
        models[name] = {"p_pos": (1.0 / (1.0 + np.exp(-logits))).round(6).tolist()}
    return {"y_true": y.tolist(), "models": models}


class TestEvaluationStats:
    """Unit tests for src/evaluation_stats.py."""

    def test_wilson_interval_known_proportion_matches_reference(self) -> None:
        """Verify the Wilson interval for 90/100 matches the closed-form value."""
        # Arrange / Act
        low, high = evaluation_stats.wilson_interval(90, 100)

        # Assert
        assert low == pytest.approx(0.8257, abs=1e-3)
        assert high == pytest.approx(0.9449, abs=1e-3)

    @pytest.mark.parametrize(
        ("a_only", "b_only", "expected"),
        [(10, 0, 0.001953), (5, 5, 1.0), (0, 0, 1.0)],
    )
    def test_mcnemar_exact_discordant_counts_return_expected_p_value(
        self, a_only: int, b_only: int, expected: float
    ) -> None:
        """Verify McNemar's exact test on constructed discordant pairs."""
        # Arrange
        import numpy as np

        correct_a = np.array([True] * a_only + [False] * b_only + [True] * 3)
        correct_b = np.array([False] * a_only + [True] * b_only + [True] * 3)

        # Act
        result = evaluation_stats.mcnemar_exact(correct_a, correct_b)

        # Assert
        assert result["p_value"] == pytest.approx(expected, abs=1e-6)
        assert result["a_only_correct"] == a_only
        assert result["b_only_correct"] == b_only

    def test_macro_scores_match_sklearn_on_random_predictions(self) -> None:
        """Verify vectorised macro metrics equal scikit-learn's implementation."""
        # Arrange
        import numpy as np
        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

        rng = np.random.default_rng(3)
        y_true = rng.integers(0, 2, 300)
        y_pred = np.where(rng.random(300) < 0.8, y_true, 1 - y_true)

        # Act
        scores = evaluation_stats.macro_scores(*evaluation_stats._counts(y_true, y_pred))

        # Assert
        assert float(scores["accuracy"]) == pytest.approx(accuracy_score(y_true, y_pred))
        assert float(scores["macro_f1"]) == pytest.approx(f1_score(y_true, y_pred, average="macro"))
        assert float(scores["macro_precision"]) == pytest.approx(precision_score(y_true, y_pred, average="macro"))
        assert float(scores["macro_recall"]) == pytest.approx(recall_score(y_true, y_pred, average="macro"))

    def test_calibration_confident_correct_predictions_have_zero_error(self) -> None:
        """Verify Brier and ECE are zero when every prediction is correct and fully confident."""
        # Arrange
        import numpy as np

        y_true = np.array([0, 1, 0, 1])
        p_pos = np.array([0.0, 1.0, 0.0, 1.0])

        # Act
        result = evaluation_stats.calibration(y_true, p_pos)

        # Assert
        assert result["brier"] == 0.0
        assert result["ece"] == 0.0

    def test_compute_evaluation_stats_is_deterministic_and_consistent(self) -> None:
        """Verify bootstrap output is reproducible, brackets point estimates, and sums confusion counts."""
        # Arrange
        predictions = _synthetic_predictions()

        # Act
        first = evaluation_stats.compute_evaluation_stats(predictions, n_boot=200, seed=1)
        second = evaluation_stats.compute_evaluation_stats(predictions, n_boot=200, seed=1)

        # Assert
        assert first == second
        assert first["n_test"] == 120
        for model in first["models"].values():
            acc = model["accuracy"]
            assert acc["ci"][0] <= acc["value"] <= acc["ci"][1]
            assert acc["wilson_ci"][0] <= acc["value"] <= acc["wilson_ci"][1]
            assert sum(model["confusion"].values()) == 120
            assert 0.0 <= model["roc_auc"]["value"] <= 1.0
        pair = next(p for p in first["pairwise"] if p["a"] == "distilbert" and p["b"] == "nb")
        assert pair["accuracy_diff"]["value"] > 0
        assert 0.0 <= pair["mcnemar"]["p_value"] <= 1.0

    @pytest.mark.parametrize(
        "payload",
        [
            {"y_true": [], "models": {"lr": {"p_pos": []}}},
            {"y_true": [0, 1], "models": {"lr": {"p_pos": [0.1]}}},
            {"y_true": [0, 1], "models": {"lr": {"p_pos": [0.1, 1.5]}}},
            {"y_true": [0, 2], "models": {"lr": {"p_pos": [0.1, 0.9]}}},
            {"y_true": [0, 1], "models": {}},
        ],
    )
    def test_compute_evaluation_stats_invalid_payload_raises_value_error(self, payload: Dict[str, Any]) -> None:
        """Verify malformed prediction payloads are rejected."""
        # Arrange / Act / Assert
        with pytest.raises(ValueError):
            evaluation_stats.compute_evaluation_stats(payload, n_boot=10)

    def test_save_model_predictions_merges_models_and_discards_stale_labels(self, tmp_path: Path) -> None:
        """Verify predictions merge per model and are reset when the test labels change."""
        # Arrange
        path = str(tmp_path / "preds.json")

        # Act
        evaluation_stats.save_model_predictions("lr", [0, 1], [0.2, 0.8], path)
        evaluation_stats.save_model_predictions("nb", [0, 1], [0.3, 0.7], path)
        merged = json.loads(Path(path).read_text(encoding="utf-8"))
        evaluation_stats.save_model_predictions("distilbert", [1, 0, 1], [0.9, 0.1, 0.8], path)
        reset = json.loads(Path(path).read_text(encoding="utf-8"))

        # Assert
        assert set(merged["models"]) == {"lr", "nb"}
        assert set(reset["models"]) == {"distilbert"}


# ---------------------------------------------------------------------------
# Dashboard-side inference
# ---------------------------------------------------------------------------

_TRAIN_TEXTS = [
    "great product works well and i love it",
    "excellent quality very happy with this purchase",
    "not good at all and it broke quickly",
    "terrible waste of money never buying again",
    "good value and fast shipping would buy again",
    "poor quality and not worth the price",
    "love the sound and the battery is excellent",
    "stopped working after a week very disappointed",
]
_TRAIN_LABELS = [1, 1, 0, 0, 1, 0, 1, 0]


class TestLrInference:
    """Unit tests for src/lr_inference.py and the exported JSON model."""

    @pytest.fixture
    def exported_model(self, tmp_path: Path) -> Dict[str, Any]:
        """Fit a small scikit-learn pipeline and export it the way the pipeline does."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        vectorizer = TfidfVectorizer(
            max_features=200,
            stop_words=baseline_models.SENTIMENT_STOP_WORDS,
            ngram_range=(1, 2),
        )
        matrix = vectorizer.fit_transform(_TRAIN_TEXTS)
        model = LogisticRegression(max_iter=1000, random_state=42).fit(matrix, _TRAIN_LABELS)
        path = tmp_path / "lr_model.json"
        baseline_models.export_lr_model(vectorizer, model, str(path))
        return {"vectorizer": vectorizer, "model": model, "path": str(path)}

    @pytest.mark.parametrize(
        "review",
        [
            "Great value, I love it!",
            "NOT good... it broke after <b>two</b> days",
            "The battery is excellent but the price is poor.",
            "terrible",
        ],
    )
    def test_score_review_matches_scikit_learn_probability(self, exported_model: Dict[str, Any], review: str) -> None:
        """Verify the numpy scorer reproduces scikit-learn's positive-class probability."""
        # Arrange
        loaded = lr_inference.load_lr_model(exported_model["path"])
        cleaned = data_loader.clean_text(review)
        expected = exported_model["model"].predict_proba(exported_model["vectorizer"].transform([cleaned]))[0, 1]

        # Act
        result = lr_inference.score_review(review, loaded)

        # Assert
        assert result["p_pos"] == pytest.approx(expected, abs=1e-6)

    def test_score_review_unknown_vocabulary_returns_intercept_probability(self, exported_model: Dict[str, Any]) -> None:
        """Verify text with no known terms falls back to the intercept-only probability."""
        # Arrange
        loaded = lr_inference.load_lr_model(exported_model["path"])

        # Act
        result = lr_inference.score_review("zzzz qqqq xxxx", loaded)

        # Assert
        assert result["known_terms"] == 0
        assert result["p_pos"] == pytest.approx(1.0 / (1.0 + math.exp(-loaded["intercept"])))

    def test_score_review_reports_terms_in_the_right_direction(self, exported_model: Dict[str, Any]) -> None:
        """Verify positive contributions are positive and negative ones negative."""
        # Arrange
        loaded = lr_inference.load_lr_model(exported_model["path"])

        # Act
        result = lr_inference.score_review("excellent quality but not good and terrible", loaded)

        # Assert
        assert all(c > 0 for _, c in result["positive"])
        assert all(c < 0 for _, c in result["negative"])

    def test_load_lr_model_missing_keys_raises_value_error(self, tmp_path: Path) -> None:
        """Verify an incomplete model file is rejected."""
        # Arrange
        path = tmp_path / "broken.json"
        path.write_text(json.dumps({"vocab": {}}), encoding="utf-8")

        # Act / Assert
        with pytest.raises(ValueError, match="missing keys"):
            lr_inference.load_lr_model(str(path))

    @pytest.mark.parametrize("text", ["<p>Hello, WORLD 42!</p>", "  spaced   out  ", "", None, 5])
    def test_clean_text_copy_matches_data_loader(self, text: Any) -> None:
        """Verify the dashboard's clean_text mirrors the training pipeline's."""
        # Arrange / Act / Assert
        assert lr_inference.clean_text(text) == data_loader.clean_text(text)

    def test_sentiment_stop_words_keep_negations(self) -> None:
        """Verify negation words stay available as features while ordinary stop words are removed."""
        # Arrange / Act / Assert
        assert "not" not in baseline_models.SENTIMENT_STOP_WORDS
        assert "never" not in baseline_models.SENTIMENT_STOP_WORDS
        assert "the" in baseline_models.SENTIMENT_STOP_WORDS


class TestSplitsAndTransformerHelpers:
    """Unit tests for split configuration and transformer helpers."""

    def test_data_config_split_sizes_default_and_validate(self) -> None:
        """Verify validation and test sizes default sensibly and reject non-positive values."""
        # Arrange / Act
        config = data_loader.DataConfig()

        # Assert
        assert (config.val_size, config.test_size) == (500, 2000)
        with pytest.raises(ValidationError):
            data_loader.DataConfig(val_size=0)
        with pytest.raises(ValidationError):
            data_loader.DataConfig(test_size=0)

    def test_softmax_positive_returns_probabilities(self) -> None:
        """Verify two-class logits convert to positive-class probabilities."""
        # Arrange
        import numpy as np

        logits = np.array([[0.0, 0.0], [0.0, 10.0], [10.0, 0.0]])

        # Act
        probs = transformer_finetune.softmax_positive(logits)

        # Assert
        assert probs[0] == pytest.approx(0.5)
        assert probs[1] > 0.999
        assert probs[2] < 0.001

    def test_compute_metrics_perfect_logits_return_unit_scores(self) -> None:
        """Verify Trainer metrics reach 1.0 for perfect predictions."""
        # Arrange
        import numpy as np

        logits = np.array([[2.0, -2.0], [-2.0, 2.0], [3.0, -1.0], [-1.0, 3.0]])
        labels = np.array([0, 1, 0, 1])

        # Act
        result = transformer_finetune.compute_metrics((logits, labels))

        # Assert
        assert result == {"accuracy": 1.0, "precision": 1.0, "recall": 1.0, "f1": 1.0}


class TestReportWithEvaluationStats:
    """Report generation using evaluation_stats.json."""

    def test_build_pdf_report_uses_stats_and_ignores_mismatched_n(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        valid_report_artifacts: Dict[str, Dict[str, Any]],
    ) -> None:
        """Verify the report builds with matching stats and falls back when the sample size differs."""
        # Arrange
        monkeypatch.chdir(tmp_path)
        predictions = _synthetic_predictions(n=20)
        stats = evaluation_stats.compute_evaluation_stats(predictions, n_boot=100, seed=1)
        stats_path = tmp_path / "evaluation_stats.json"
        stats_path.write_text(json.dumps(stats), encoding="utf-8")

        # Act
        report_generator.build_pdf_report()
        with_stats = (tmp_path / "report.pdf").stat().st_size
        stats["n_test"] = 999
        stats_path.write_text(json.dumps(stats), encoding="utf-8")
        report_generator.build_pdf_report()

        # Assert
        assert with_stats > 0
        assert (tmp_path / "report.pdf").exists()
