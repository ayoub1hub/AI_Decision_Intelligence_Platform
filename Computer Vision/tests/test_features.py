"""Tests for deterministic image feature extraction."""

import numpy as np
import pytest
from PIL import Image, ImageDraw

from cv_engine import extract_features


def test_features_have_fixed_size_and_finite_values() -> None:
    image = Image.new("RGB", (30, 45), color="navy")

    features = extract_features(image)

    assert features.shape == (16 * 9 + 3 * 8,)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()


def test_shape_changes_affect_features() -> None:
    blank = Image.new("RGB", (64, 64), color="white")
    shape = Image.new("RGB", (64, 64), color="white")
    ImageDraw.Draw(shape).rectangle((12, 12, 50, 50), fill="black")

    assert not np.allclose(extract_features(blank), extract_features(shape))


@pytest.mark.parametrize("image_size", [(0, 64), (64, 64)])
def test_invalid_feature_options_are_reported(image_size) -> None:
    image = Image.new("RGB", (32, 32))
    if image_size == (64, 64):
        with pytest.raises(ValueError, match="positive"):
            extract_features(image, color_bins=0)
    else:
        with pytest.raises(ValueError, match="positive"):
            extract_features(image, image_size=image_size)
