"""Unit tests for model artifact loading and prediction validation."""

import joblib
import numpy as np
import pytest

from vertex_poc.service import PredictionService


class FakeEstimator:
    def predict(self, frame):
        return frame["score"].to_numpy(dtype=np.float64) * 2


def make_artifact():
    return {
        "estimator": FakeEstimator(),
        "feature_columns": ("score",),
        "task": "regression",
        "target": "result",
    }


def test_predictions_align_fields_to_training_order() -> None:
    service = PredictionService(make_artifact())

    result = service.predict_instances([{"other": "ignored", "score": 2}, {"score": 3}])

    assert result == [4.0, 6.0]


def test_service_loads_joblib_artifact(tmp_path) -> None:
    path = tmp_path / "model.joblib"
    joblib.dump(make_artifact(), path)

    service = PredictionService.from_path(path)

    assert service.predict_instances([{"score": 4}]) == [8.0]


def test_prediction_rejects_missing_features() -> None:
    with pytest.raises(ValueError, match="score"):
        PredictionService(make_artifact()).predict_instances([{"other": 1}])


@pytest.mark.parametrize("instances", [[], ["not an object"]])
def test_prediction_rejects_invalid_instances(instances) -> None:
    with pytest.raises(ValueError):
        PredictionService(make_artifact()).predict_instances(instances)
