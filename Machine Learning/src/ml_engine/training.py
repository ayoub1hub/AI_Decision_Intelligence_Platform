"""Train and persist baseline models for tabular classification and regression."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

Task = Literal["classification", "regression"]

_MODELS: dict[Task, dict[str, type]] = {
    "classification": {
        "logistic_regression": LogisticRegression,
        "random_forest": RandomForestClassifier,
    },
    "regression": {
        "linear_regression": LinearRegression,
        "random_forest": RandomForestRegressor,
    },
}


@dataclass(frozen=True)
class TrainingResult:
    """A fitted estimator and its held-out evaluation metrics."""

    estimator: Pipeline
    task: Task
    target: str
    model_name: str
    metrics: dict[str, float]
    feature_columns: tuple[str, ...]


def _build_estimator(
    features: pd.DataFrame, task: Task, model_name: str, random_state: int
) -> Pipeline:
    numeric = list(features.select_dtypes(include="number").columns)
    categorical = [name for name in features.columns if name not in numeric]
    transformers: list[tuple[str, Pipeline, list[str]]] = []

    if numeric:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(
                                strategy="constant", fill_value="__missing__", keep_empty_features=True
                            ),
                        ),
                        ("one_hot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            )
        )

    model_type = _MODELS[task][model_name]
    if model_name == "random_forest":
        model = model_type(n_estimators=200, random_state=random_state, n_jobs=-1)
    elif model_name == "logistic_regression":
        model = model_type(max_iter=1000, random_state=random_state)
    else:
        model = model_type()

    preprocessing = ColumnTransformer(transformers, remainder="drop")
    return Pipeline([("preprocessing", preprocessing), ("model", model)])


def train_model(
    data: pd.DataFrame,
    target: str,
    *,
    task: Task = "classification",
    model_name: str | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> TrainingResult:
    """Fit a preprocessing and estimator pipeline, then score its test split.

    Numeric columns receive median imputation and scaling. Other columns receive
    missing-value imputation and one-hot encoding. The returned estimator keeps
    preprocessing attached so future records go through the same transformations.
    """
    if task not in _MODELS:
        raise ValueError("task must be 'classification' or 'regression'")
    if model_name is None:
        model_name = "random_forest" if task == "classification" else "linear_regression"
    if model_name not in _MODELS[task]:
        choices = ", ".join(sorted(_MODELS[task]))
        raise ValueError(f"model_name for {task} must be one of: {choices}")
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if target not in data.columns:
        raise ValueError(f"target column {target!r} is not in the dataset")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")

    clean = data.dropna(subset=[target]).copy()
    if len(clean) < 4:
        raise ValueError("at least 4 rows with a target value are required")
    features = clean.drop(columns=[target])
    if features.shape[1] == 0:
        raise ValueError("the dataset must include at least one feature column")
    if features.columns.has_duplicates:
        raise ValueError("feature column names must be unique")
    labels = clean[target]
    if task == "classification" and labels.nunique() < 2:
        raise ValueError("classification requires at least two target classes")

    stratify = None
    if task == "classification":
        counts = labels.value_counts()
        class_count = len(counts)
        test_count = max(1, int(len(clean) * test_size))
        train_count = len(clean) - test_count
        if counts.min() >= 2 and test_count >= class_count and train_count >= class_count:
            stratify = labels

    try:
        x_train, x_test, y_train, y_test = train_test_split(
            features,
            labels,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify,
        )
    except ValueError as exc:
        raise ValueError(f"unable to create a train/test split: {exc}") from exc

    estimator = _build_estimator(features, task, model_name, random_state)
    estimator.fit(x_train, y_train)
    predictions = estimator.predict(x_test)

    if task == "classification":
        metrics = {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
            "precision_macro": float(precision_score(y_test, predictions, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y_test, predictions, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
        }
    else:
        metrics = {
            "mae": float(mean_absolute_error(y_test, predictions)),
            "rmse": float(mean_squared_error(y_test, predictions) ** 0.5),
            "r2": float(r2_score(y_test, predictions)),
        }

    return TrainingResult(
        estimator=estimator,
        task=task,
        target=target,
        model_name=model_name,
        metrics=metrics,
        feature_columns=tuple(features.columns),
    )


def save_artifact(result: TrainingResult, path: str | Path) -> Path:
    """Save a training result and its metadata as a joblib artifact."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "estimator": result.estimator,
            "task": result.task,
            "target": result.target,
            "model_name": result.model_name,
            "metrics": result.metrics,
            "feature_columns": result.feature_columns,
        },
        destination,
    )
    return destination


def load_artifact(path: str | Path) -> dict[str, Any]:
    """Load a model artifact created by :func:`save_artifact`."""
    artifact = joblib.load(path)
    required = {"estimator", "task", "target", "model_name", "metrics", "feature_columns"}
    if not isinstance(artifact, dict) or not required.issubset(artifact):
        raise ValueError("file is not a supported ml_engine model artifact")
    return artifact


def predict(artifact: dict[str, Any], data: pd.DataFrame) -> pd.Series:
    """Generate predictions from a loaded artifact, aligning its feature columns."""
    feature_columns = artifact["feature_columns"]
    missing = [column for column in feature_columns if column not in data.columns]
    if missing:
        raise ValueError(f"prediction data is missing feature columns: {', '.join(missing)}")
    return pd.Series(artifact["estimator"].predict(data.loc[:, feature_columns]), index=data.index)
