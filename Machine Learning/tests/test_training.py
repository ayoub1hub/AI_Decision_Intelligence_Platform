"""Tests for classification, regression, and persisted prediction workflows."""

import numpy as np
import pandas as pd
import pytest

from ml_engine import load_artifact, predict, save_artifact, train_model


def classification_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "score": list(range(30)),
            "group": ["low", "high"] * 15,
            "label": ["no"] * 15 + ["yes"] * 15,
        }
    )


def test_classification_handles_numeric_categorical_and_missing_features() -> None:
    data = classification_data()
    data.loc[0, "score"] = np.nan
    data.loc[1, "group"] = None

    result = train_model(data, "label", model_name="logistic_regression")

    assert set(result.metrics) == {
        "accuracy",
        "balanced_accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
    }
    assert all(0 <= score <= 1 for score in result.metrics.values())


def test_regression_returns_regression_metrics() -> None:
    data = pd.DataFrame(
        {
            "area": np.arange(40, dtype=float),
            "rooms": np.tile([1, 2, 3, 4], 10),
            "price": 1200 * np.arange(40, dtype=float) + 8000,
        }
    )

    result = train_model(data, "price", task="regression")

    assert set(result.metrics) == {"mae", "rmse", "r2"}
    assert result.metrics["mae"] < 1e-8
    assert result.metrics["r2"] == pytest.approx(1.0)


def test_saved_artifact_predicts_after_reload(tmp_path) -> None:
    data = classification_data()
    result = train_model(data, "label", model_name="logistic_regression")
    path = save_artifact(result, tmp_path / "models" / "model.joblib")
    artifact = load_artifact(path)

    predictions = predict(artifact, pd.DataFrame({"group": ["new-value"], "score": [31]}))

    assert path.exists()
    assert predictions.tolist() in (["no"], ["yes"])
    assert artifact["target"] == "label"


def test_missing_target_column_is_reported() -> None:
    with pytest.raises(ValueError, match="target column"):
        train_model(classification_data(), "missing")


def test_classification_requires_multiple_classes() -> None:
    data = classification_data()
    data["label"] = "only-class"

    with pytest.raises(ValueError, match="at least two target classes"):
        train_model(data, "label")


@pytest.mark.parametrize("test_size", [0, 1, -0.1, 1.1])
def test_test_size_must_be_a_fraction(test_size: float) -> None:
    with pytest.raises(ValueError, match="test_size"):
        train_model(classification_data(), "label", test_size=test_size)
