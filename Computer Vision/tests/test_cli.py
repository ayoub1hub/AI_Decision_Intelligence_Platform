"""Tests for the image classifier command line workflow."""

from PIL import Image, ImageDraw

from cv_engine.cli import main


def test_train_and_predict_commands(tmp_path, capsys) -> None:
    data_dir = tmp_path / "images"
    for label, color in (("dark", "black"), ("light", "white")):
        class_dir = data_dir / label
        class_dir.mkdir(parents=True)
        for index in range(4):
            image = Image.new("RGB", (32, 32), color)
            ImageDraw.Draw(image).rectangle((index + 2, 2, index + 10, 10), fill="red")
            image.save(class_dir / f"{index}.png")
    model_path = tmp_path / "models" / "model.joblib"
    new_image = tmp_path / "new.png"
    Image.new("RGB", (40, 25), "white").save(new_image)

    assert main(["train", "--data", str(data_dir), "--output", str(model_path)]) == 0
    assert '"balanced_accuracy"' in capsys.readouterr().out
    assert main(["predict", "--model", str(model_path), "--images", str(new_image)]) == 0
    assert str(new_image) in capsys.readouterr().out
