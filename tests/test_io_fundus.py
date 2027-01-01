from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from preprocess.common.io_fundus import (
    ImageIOError,
    image_size,
    read_gray,
    read_rgb,
    write_image,
)


def test_rgb_png_roundtrip_and_header(tmp_path):
    rgb = np.zeros((5, 7, 3), dtype=np.uint8)
    rgb[0, 0] = [255, 0, 0]
    rgb[1, 1] = [0, 255, 0]
    rgb[4, 6] = [0, 0, 255]
    path = tmp_path / "rgb.png"

    write_image(path, rgb)
    assert image_size(path) == (7, 5)
    loaded = read_rgb(path)
    assert loaded.dtype == np.uint8
    assert loaded.shape == (5, 7, 3)
    np.testing.assert_array_equal(loaded, rgb)


def test_gray_png_roundtrip_and_channel_conversions(tmp_path):
    gray = np.arange(24, dtype=np.uint8).reshape(4, 6)
    gray_path = tmp_path / "gray.png"
    write_image(gray_path, gray)
    assert image_size(gray_path) == (6, 4)
    loaded_gray = read_gray(gray_path)
    assert loaded_gray.dtype == np.uint8
    assert loaded_gray.shape == (4, 6)
    np.testing.assert_array_equal(loaded_gray, gray)

    as_rgb = read_rgb(gray_path)
    assert as_rgb.shape == (4, 6, 3)
    assert np.array_equal(as_rgb[..., 0], gray)
    assert np.array_equal(as_rgb[..., 1], gray)
    assert np.array_equal(as_rgb[..., 2], gray)

    rgb = np.zeros((4, 6, 3), dtype=np.uint8)
    rgb[..., 0] = 200
    rgb[..., 1] = 80
    rgb[..., 2] = 20
    rgb_path = tmp_path / "rgb.png"
    write_image(rgb_path, rgb)
    expected_gray = np.asarray(Image.fromarray(rgb).convert("L"), dtype=np.uint8)
    np.testing.assert_array_equal(read_gray(rgb_path), expected_gray)


def test_jpeg_roundtrip_keeps_shape(tmp_path):
    rgb = np.full((12, 16, 3), 90, dtype=np.uint8)
    rgb[:4, :, 0] = 200
    path = tmp_path / "photo.jpg"

    write_image(path, rgb)
    assert image_size(path) == (16, 12)
    loaded = read_rgb(path)
    assert loaded.shape == (12, 16, 3)
    assert loaded.dtype == np.uint8
    assert loaded.mean() == pytest.approx(rgb.mean(), abs=3.0)


def test_read_rgb_converts_rgba(tmp_path):
    rgba = np.zeros((3, 4, 4), dtype=np.uint8)
    rgba[..., 0] = 10
    rgba[..., 1] = 20
    rgba[..., 2] = 30
    rgba[..., 3] = 128
    path = tmp_path / "rgba.png"
    Image.fromarray(rgba).save(path)

    loaded = read_rgb(path)
    assert loaded.shape == (3, 4, 3)
    np.testing.assert_array_equal(loaded, rgba[..., :3])


def test_write_image_creates_parent_and_supports_chinese_path(tmp_path):
    rgb = np.full((3, 4, 3), 77, dtype=np.uint8)
    path = tmp_path / "中文目录" / "子目录" / "图像.png"
    write_image(path, rgb)
    assert path.is_file()
    np.testing.assert_array_equal(read_rgb(path), rgb)


def test_write_image_rejects_invalid_arrays(tmp_path):
    with pytest.raises(ValueError, match="suffix"):
        write_image(tmp_path / "no_suffix", np.zeros((2, 2), dtype=np.uint8))

    with pytest.raises(TypeError, match="uint8"):
        write_image(tmp_path / "float.png", np.zeros((2, 2), dtype=np.float32))

    with pytest.raises(ValueError, match="expected"):
        write_image(tmp_path / "rgba.png", np.zeros((2, 2, 4), dtype=np.uint8))

    with pytest.raises(ValueError, match="expected"):
        write_image(tmp_path / "one_d.png", np.zeros((5,), dtype=np.uint8))


def test_missing_and_corrupt_images_raise_image_io_error(tmp_path):
    missing = tmp_path / "missing.png"
    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"this is not an image")

    for path in (missing, corrupt):
        with pytest.raises(ImageIOError):
            image_size(path)
        with pytest.raises(ImageIOError):
            read_rgb(path)
        with pytest.raises(ImageIOError):
            read_gray(path)
