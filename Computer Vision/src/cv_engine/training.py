"""Train image classifiers from folders arranged by class."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from cv_engine.features import extract_features

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def _collect_dataset(data_dir: str | Path) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    root = Path(data_dir)
    if not root.is_dir():
        raise ValueError(f"image dataset directory does not exist: {root}")
    class_dirs = sorted(path for path in root.iterdir() if path.is_dir())
    classes = tuple(path.name for path in class_dirs)
    if len(classes) < 2:
        raise ValueError("dataset must contain at least two class subdirectories")

    features: list[np.ndarray] = []
    labels: list[str] = []
    for class_dir in class_dirs:
        image_paths = sorted(
            path for path in class_dir.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not image_paths:
            raise ValueError(f"class directory {class_dir.name!r} contains no supported images")
        for image_path in image_paths:
            try:
                features.append(extract_features(image_path))
            except (OSError, ValueError) as exc:
                raise ValueError(f"could not read image {image_path}: {exc}") from exc
            labels.append(class_dir.name)

    return np.stack(features), np.asarray(labels), classes


def train_model(
    data_dir: str | Path,
    *,
    test_size: float = 0.25,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train a linear SVM on per-image shape and color features."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    features, labels, classes = _collect_dataset(data_dir)
    counts = np.unique(labels, return_counts=True)[1]
    if counts.min() < 2:
        raise ValueError("each class needs at least two images for a train/test split")

    test_count = max(1, int(np.ceil(len(labels) * test_size)))
    train_count = len(labels) - test_count
    stratify = labels if test_count >= len(classes) and train_count >= len(classes) else None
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

    estimator = make_pipeline(StandardScaler(), SVC(kernel="linear", class_weight="balanced"))
    estimator.fit(x_train, y_train)
    predicted = estimator.predict(x_test)
    return {
        "estimator": estimator,
        "classes": classes,
        "image_size": (64, 64),
        "metrics": {
            "accuracy": float(accuracy_score(y_test, predicted)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, predicted)),
            "f1_macro": float(f1_score(y_test, predicted, average="macro", zero_division=0)),
        },
        "images": len(labels),
    }


def save_artifact(artifact: dict[str, Any], path: str | Path) -> Path:
    """Save a model artifact produced by :func:`train_model`."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, destination)
    return destination


def load_artifact(path: str | Path) -> dict[str, Any]:
    """Load a saved image classifier."""
    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or not {"estimator", "classes", "image_size"}.issubset(artifact):
        raise ValueError("file is not a supported cv_engine model artifact")
    return artifact


def predict(artifact: dict[str, Any], images: list[str | Path]) -> list[str]:
    """Classify a list of image paths using a saved model."""
    image_size = tuple(artifact["image_size"])
    matrix = np.stack(
        [extract_features(path, image_size=image_size) for path in images], axis=0
    )
    return [str(label) for label in artifact["estimator"].predict(matrix)]
