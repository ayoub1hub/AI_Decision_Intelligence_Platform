"""Command line tools for training and applying tabular models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ml_engine.training import load_artifact, predict, save_artifact, train_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ml_engine", description="Train and use tabular ML models")
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="train and evaluate a model from a CSV file")
    train.add_argument("--data", required=True, type=Path, help="input CSV file")
    train.add_argument("--target", required=True, help="target column")
    train.add_argument("--task", choices=("classification", "regression"), default="classification")
    train.add_argument(
        "--model",
        choices=("logistic_regression", "linear_regression", "random_forest"),
        help="model to train (defaults to random forest for classification, linear regression otherwise)",
    )
    train.add_argument("--test-size", type=float, default=0.2)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--output", required=True, type=Path, help="where to save the model artifact")

    apply_model = commands.add_parser("predict", help="predict records from a CSV file")
    apply_model.add_argument("--model", required=True, type=Path, help="saved model artifact")
    apply_model.add_argument("--data", required=True, type=Path, help="input feature CSV file")
    apply_model.add_argument("--output", required=True, type=Path, help="output CSV file")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            data = pd.read_csv(args.data)
            result = train_model(
                data,
                args.target,
                task=args.task,
                model_name=args.model,
                test_size=args.test_size,
                random_state=args.seed,
            )
            artifact_path = save_artifact(result, args.output)
            print(
                json.dumps(
                    {
                        "task": result.task,
                        "model": result.model_name,
                        "target": result.target,
                        "metrics": result.metrics,
                        "artifact": str(artifact_path),
                    },
                    indent=2,
                )
            )
        else:
            artifact = load_artifact(args.model)
            records = pd.read_csv(args.data)
            output = records.copy()
            output["prediction"] = predict(artifact, records)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            output.to_csv(args.output, index=False)
            print(f"Saved {len(output)} predictions to {args.output}")
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    return 0
