"""Dependency-light image normalization and feature extraction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def _read_rgb(image: str | Path | Image.Image, image_size: tuple[int, int]) -> np.ndarray:
    if isinstance(image, Image.Image):
        normalized = ImageOps.exif_transpose(image).convert("RGB")
    else:
        with Image.open(image) as opened:
            normalized = ImageOps.exif_transpose(opened).convert("RGB")
            normalized.load()
    resized = normalized.resize(image_size, Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255.0


def extract_features(
    image: str | Path | Image.Image,
    *,
    image_size: tuple[int, int] = (64, 64),
    cells_per_axis: int = 4,
    orientation_bins: int = 9,
    color_bins: int = 8,
) -> np.ndarray:
    """Return normalized HOG-like shape features plus RGB color histograms.

    Inputs are EXIF-corrected, converted to RGB, and resized before feature
    extraction. Output dimensionality is stable for images of different sizes.
    """
    if min(*image_size, cells_per_axis, orientation_bins, color_bins) <= 0:
        raise ValueError("image dimensions, cell count, and bin counts must be positive")
    if image_size[0] % cells_per_axis or image_size[1] % cells_per_axis:
        raise ValueError("image dimensions must be divisible by cells_per_axis")

    rgb = _read_rgb(image, image_size)
    gray = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    gradient_y, gradient_x = np.gradient(gray)
    magnitude = np.hypot(gradient_x, gradient_y)
    orientation = np.mod(np.arctan2(gradient_y, gradient_x), np.pi)

    cell_h = image_size[1] // cells_per_axis
    cell_w = image_size[0] // cells_per_axis
    shape_histograms: list[np.ndarray] = []
    for row in range(cells_per_axis):
        for column in range(cells_per_axis):
            y_slice = slice(row * cell_h, (row + 1) * cell_h)
            x_slice = slice(column * cell_w, (column + 1) * cell_w)
            histogram, _ = np.histogram(
                orientation[y_slice, x_slice],
                bins=orientation_bins,
                range=(0.0, np.pi),
                weights=magnitude[y_slice, x_slice],
            )
            shape_histograms.append(histogram.astype(np.float32))

    shape = np.concatenate(shape_histograms)
    shape /= max(float(np.linalg.norm(shape)), 1e-12)
    colors = np.concatenate(
        [
            np.histogram(channel, bins=color_bins, range=(0.0, 1.0))[0].astype(np.float32)
            / (image_size[0] * image_size[1])
            for channel in np.moveaxis(rgb, -1, 0)
        ]
    )
    return np.concatenate([shape, colors]).astype(np.float32)
