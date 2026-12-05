"""Tests for image dataset training and persistence."""

import numpy as np
import pytest
from PIL import Image, ImageDraw

from cv_engine import load_artifact, predict, train_model
from cv_engine.training import save_artifact


def make_dataset(root, count: int = 6):
    for label in ("circle", "stripe", "square"):
        class_dir = root / label
        class_dir.mkdir(parents=True)
        for index in range(count):
            image = Image.new("RGB", (48, 48), "white")
            draw = ImageDraw.Draw(image)
            if label == "circle":
                draw.ellipse((8 + index % 3, 8, 38, 38), fill="red")
            elif label == "stripe":
                draw.rectangle((5, 8, 15, 40), fill="blue")
                draw.rectangle((25, 8, 35, 40), fill="blue")
            else:
                draw.rectangle((9, 9, 39, 39), fill="green")
            image.save(class_dir / f"{index}.png")


def test_train_save_and_predict_on_images(tmp_path) -> None:
    data_dir = tmp_path / "images"
    make_dataset(data_dir)
    artifact = train_model(data_dir)
    model_path = save_artifact(artifact, tmp_path / "models" / "shapes.joblib")
    loaded = load_artifact(model_path)
    new_image = tmp_path / "new.png"
    Image.new("RGB", (37, 61), "white").save(new_image)

    prediction = predict(loaded, [new_image])

    assert set(loaded["metrics"]) == {"accuracy", "balanced_accuracy", "f1_macro"}
    assert np.isfinite(list(loaded["metrics"].values())).all()
    assert prediction[0] in loaded["classes"]


def test_training_requires_multiple_classes(tmp_path) -> None:
    class_dir = tmp_path / "only-class"
    class_dir.mkdir()
    Image.new("RGB", (20, 20)).save(class_dir / "one.png")
    Image.new("RGB", (20, 20)).save(class_dir / "two.png")

    with pytest.raises(ValueError, match="two class"):
        train_model(tmp_path)


def test_training_requires_two_images_per_class(tmp_path) -> None:
    for label in ("first", "second"):
        class_dir = tmp_path / label
        class_dir.mkdir()
        Image.new("RGB", (20, 20)).save(class_dir / "one.png")

    with pytest.raises(ValueError, match="two images"):
        train_model(tmp_path)
