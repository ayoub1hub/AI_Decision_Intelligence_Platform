"""Command line workflow tests."""

import pandas as pd

from ml_engine.cli import main


def test_train_and_predict_commands(tmp_path, capsys) -> None:
    rows = 30
    data = pd.DataFrame(
        {
            "reading": list(range(rows)),
            "kind": ["a", "b"] * (rows // 2),
            "result": ["low"] * 15 + ["high"] * 15,
        }
    )
    training_csv = tmp_path / "training.csv"
    prediction_csv = tmp_path / "new.csv"
    artifact_path = tmp_path / "artifacts" / "model.joblib"
    output_csv = tmp_path / "out" / "predictions.csv"
    data.to_csv(training_csv, index=False)
    pd.DataFrame({"reading": [31, 32], "kind": ["a", "unknown"]}).to_csv(
        prediction_csv, index=False
    )

    assert main(
        [
            "train",
            "--data",
            str(training_csv),
            "--target",
            "result",
            "--model",
            "logistic_regression",
            "--output",
            str(artifact_path),
        ]
    ) == 0
    assert '"f1_macro"' in capsys.readouterr().out
    assert main(
        [
            "predict",
            "--model",
            str(artifact_path),
            "--data",
            str(prediction_csv),
            "--output",
            str(output_csv),
        ]
    ) == 0

    assert pd.read_csv(output_csv)["prediction"].notna().all()
