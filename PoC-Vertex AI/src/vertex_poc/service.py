"""Load a tabular ML artifact and return JSON-safe batch predictions."""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


class PredictionService:
    """Serve the joblib artifact format produced by the Machine Learning module."""

    def __init__(self, artifact: dict[str, Any]) -> None:
        required = {"estimator", "feature_columns", "task", "target"}
        if not isinstance(artifact, dict) or not required.issubset(artifact):
            raise ValueError("model artifact is missing required fields")
        self.artifact = artifact

    @classmethod
    def from_path(cls, path: str | Path) -> PredictionService:
        """Load a local joblib model artifact."""
        return cls(joblib.load(path))

    @classmethod
    def from_storage_uri(cls, uri: str) -> PredictionService:
        """Load one model artifact from a ``gs://bucket/prefix`` directory."""
        if not uri.startswith("gs://"):
            return cls.from_path(uri)
        try:
            from google.cloud import storage
        except ImportError as exc:
            raise RuntimeError("install the 'gcs' extra to load a Vertex AI model from Cloud Storage") from exc

        bucket_name, _, prefix = uri[5:].partition("/")
        if not bucket_name:
            raise ValueError("AIP_STORAGE_URI must include a Cloud Storage bucket")
        blobs = [
            blob
            for blob in storage.Client().list_blobs(bucket_name, prefix=prefix)
            if blob.name.lower().endswith((".joblib", ".pkl"))
        ]
        if len(blobs) != 1:
            raise ValueError(f"expected one joblib model artifact in {uri}, found {len(blobs)}")
        return cls(joblib.load(io.BytesIO(blobs[0].download_as_bytes())))

    @classmethod
    def from_environment(cls) -> PredictionService:
        """Load from a local override or Vertex AI's model-artifact directory."""
        path = os.getenv("MODEL_ARTIFACT_PATH") or os.getenv("AIP_STORAGE_URI")
        if not path:
            raise RuntimeError("set MODEL_ARTIFACT_PATH locally or provide a Vertex AI AIP_STORAGE_URI")
        return cls.from_storage_uri(path)

    def predict_instances(self, instances: list[dict[str, Any]]) -> list[Any]:
        """Predict a batch of feature dictionaries and return JSON-compatible values."""
        if not isinstance(instances, list) or not instances:
            raise ValueError("instances must be a non-empty array")
        if not all(isinstance(instance, dict) for instance in instances):
            raise ValueError("each instance must be an object of feature names and values")

        columns = list(self.artifact["feature_columns"])
        missing = sorted({column for row in instances for column in columns if column not in row})
        if missing:
            raise ValueError(f"instances are missing feature columns: {', '.join(missing)}")
        frame = pd.DataFrame(instances).loc[:, columns]
        values = self.artifact["estimator"].predict(frame)
        return [self._json_value(value) for value in values]

    @classmethod
    def _json_value(cls, value: Any) -> Any:
        if isinstance(value, np.ndarray):
            return [cls._json_value(item) for item in value.tolist()]
        if isinstance(value, np.generic):
            return cls._json_value(value.item())
        if value is None or isinstance(value, (str, int, float, bool)):
            if isinstance(value, float) and not np.isfinite(value):
                raise ValueError("model returned a non-finite prediction")
            return value
        raise ValueError(f"model returned an unsupported prediction type: {type(value).__name__}")
