"""Command line interface for image model training and inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cv_engine.training import load_artifact, predict, save_artifact, train_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cv_engine", description="Train and use image classifiers")
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="train from a class-folder image dataset")
    train.add_argument("--data", required=True, type=Path, help="folder containing one subfolder per class")
    train.add_argument("--test-size", type=float, default=0.25)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--output", required=True, type=Path, help="model artifact path")

    classify = commands.add_parser("predict", help="classify one or more images")
    classify.add_argument("--model", required=True, type=Path, help="saved image model")
    classify.add_argument("--images", required=True, nargs="+", type=Path, help="image file paths")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            artifact = train_model(args.data, test_size=args.test_size, random_state=args.seed)
            save_artifact(artifact, args.output)
            print(
                json.dumps(
                    {
                        "classes": artifact["classes"],
                        "images": artifact["images"],
                        "metrics": artifact["metrics"],
                        "artifact": str(args.output),
                    },
                    indent=2,
                )
            )
        else:
            artifact = load_artifact(args.model)
            for path, label in zip(args.images, predict(artifact, args.images), strict=True):
                print(f"{path}\t{label}")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0
