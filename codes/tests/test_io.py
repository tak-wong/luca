"""Tests for image loading."""

from pathlib import Path

import numpy as np
from PIL import Image

from rficlib.io import find_bottom_band, load_gray


def test_palette_image_returns_indices(tmp_path: Path) -> None:
    indices = np.arange(256, dtype=np.uint8).reshape(16, 16)
    palette = np.repeat(np.arange(256), 3)
    palette[3 * 9 : 3 * 9 + 3] = [0, 0, 128]  # one display colour, as in the example TIFFs
    img = Image.fromarray(indices, mode="P")
    img.putpalette(palette.astype(np.uint8).tolist())
    path = tmp_path / "palette.tif"
    img.save(path)
    np.testing.assert_array_equal(load_gray(path), indices)


def test_equal_channel_rgb_returns_first_channel(tmp_path: Path) -> None:
    gray = np.random.default_rng(0).integers(0, 256, (8, 12), dtype=np.uint8)
    path = tmp_path / "rgb.bmp"
    Image.fromarray(np.stack([gray] * 3, axis=-1)).save(path)
    out = load_gray(path)
    assert out.shape == gray.shape
    np.testing.assert_array_equal(out, gray)


def test_float_image_returns_float32(tmp_path: Path) -> None:
    # Preprocessed images are stored as 32-bit float TIFFs, possibly slightly outside 0-255.
    gray = np.random.default_rng(0).uniform(-40, 250, (8, 12)).astype(np.float32)
    path = tmp_path / "float.tif"
    Image.fromarray(gray).save(path)
    out = load_gray(path)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, gray)


def test_find_bottom_band() -> None:
    img = np.random.default_rng(0).integers(0, 240, (100, 50), dtype=np.uint8)
    img[80:96] = 243  # band with a few image rows below it
    assert find_bottom_band(img) == 80
    assert find_bottom_band(img[:80]) is None
