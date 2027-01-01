from __future__ import annotations

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from _support import (  # noqa: E402
    VISTEL_REFERENCE_IMAGES,
    fov_mask_image,
    fundus_image,
    save_array,
)
from preprocess.common import fov  # noqa: E402
from preprocess.common.io_fundus import read_rgb  # noqa: E402
from preprocess.common.paths import DatasetLayout  # noqa: E402


def test_fov_config_validation_and_kernel_rounding():
    default = fov.FovConfig()
    assert default.vistel_threshold == 15
    assert default.close_kernel_ratio == 0.01
    assert default.min_close_kernel == 5

    fov.FovConfig(vistel_threshold=0)
    fov.FovConfig(vistel_threshold=254)
    with pytest.raises(ValueError):
        fov.FovConfig(vistel_threshold=-1)
    with pytest.raises(ValueError):
        fov.FovConfig(vistel_threshold=255)
    with pytest.raises(ValueError):
        fov.FovConfig(close_kernel_ratio=0.0)
    with pytest.raises(ValueError):
        fov.FovConfig(close_kernel_ratio=-0.01)
    with pytest.raises(ValueError):
        fov.FovConfig(min_close_kernel=2)

    assert fov._odd_kernel_size(4.0, 5) == 5
    assert fov._odd_kernel_size(10.0, 5) == 11
    assert fov._odd_kernel_size(0.1, 5) == 5


def test_as_binary_mask_and_mask_bbox():
    converted = fov._as_binary_mask(np.array([[0, 127], [128, 255]], dtype=np.uint8))
    assert converted.dtype == np.uint8
    assert converted.tolist() == [[0, 0], [255, 255]]
    with pytest.raises(ValueError):
        fov._as_binary_mask(np.zeros((2, 2, 1), dtype=np.uint8))

    mask = np.zeros((5, 6), dtype=np.uint8)
    mask[1:3, 2:5] = 255
    assert fov.mask_bbox(mask) == (2, 1, 5, 3)

    single = np.zeros((2, 2), dtype=np.uint8)
    single[0, 1] = 1
    assert fov.mask_bbox(single) == (1, 0, 2, 1)

    with pytest.raises(ValueError):
        fov.mask_bbox(np.zeros((3, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        fov.mask_bbox(np.zeros((3,), dtype=np.uint8))
    with pytest.raises(ValueError):
        fov.mask_bbox(np.zeros((1, 3, 3), dtype=np.uint8))


def test_compute_crop_box_and_crop_image_with_mask():
    bbox = (2, 3, 4, 5)
    shape = (10, 8)
    assert fov.compute_crop_box(bbox, shape) == (2, 3, 4, 5)
    assert fov.compute_crop_box(bbox, shape, margin=1) == (1, 2, 5, 6)
    assert fov.compute_crop_box(bbox, shape, margin=10) == (0, 0, 8, 10)

    with pytest.raises(ValueError, match="non-negative"):
        fov.compute_crop_box(bbox, shape, margin=-1)
    with pytest.raises(ValueError, match="outside"):
        fov.compute_crop_box((0, 0, 0, 1), shape)
    with pytest.raises(ValueError, match="outside"):
        fov.compute_crop_box((0, 0, 9, 1), shape)
    with pytest.raises(ValueError, match="height and width"):
        fov.compute_crop_box(bbox, (10,))

    image = np.zeros((10, 12, 3), dtype=np.uint8)
    mask = np.zeros((10, 12), dtype=np.uint8)
    mask[2:8, 3:9] = 255
    crop_box = fov.mask_bbox(mask)
    cropped_image, cropped_mask, box = fov.crop_image_and_mask(image, mask, crop_box, margin=1)
    assert box == fov.compute_crop_box(crop_box, image.shape, margin=1)
    assert cropped_image.shape[:2] == cropped_mask.shape
    assert cropped_image.shape[:2] == (box[3] - box[1], box[2] - box[0])

    with pytest.raises(ValueError, match="does not match"):
        fov.crop_image_and_mask(image, mask[:9], crop_box)


def test_crop_array_half_open_and_copy():
    array = np.arange(24, dtype=np.uint8).reshape(4, 6)
    cropped = fov.crop_array(array, (1, 1, 4, 3))
    np.testing.assert_array_equal(cropped, array[1:3, 1:4])
    cropped[0, 0] = 200
    assert array[1, 1] == 7

    with pytest.raises(ValueError):
        fov.crop_array(array, (1, 1, 1, 3))
    with pytest.raises(ValueError, match="outside"):
        fov.crop_array(array, (0, 0, 7, 3))
    with pytest.raises(ValueError):
        fov.crop_array(np.zeros((2, 2, 3, 1), dtype=np.uint8), (0, 0, 1, 1))


def test_zero_outside_fov_for_2d_and_3d():
    mask = np.zeros((4, 8), dtype=np.uint8)
    mask[1:3, 2:6] = 255

    image_2d = np.arange(32, dtype=np.uint8).reshape(4, 8)
    image_3d = np.stack([image_2d, image_2d + 1, image_2d + 2], axis=-1)
    for image in (image_2d, image_3d):
        before = image.copy()
        result = fov.zero_outside_fov(image, mask)
        assert result.shape == image.shape
        assert result.dtype == image.dtype
        np.testing.assert_array_equal(result[mask > 0], image[mask > 0])
        assert np.all(result[mask == 0] == 0)
        result[0, 0] = 99
        np.testing.assert_array_equal(image, before)

    with pytest.raises(ValueError, match="does not match"):
        fov.zero_outside_fov(image_2d, mask[:3])
    with pytest.raises(ValueError, match="fov_mask must be 2-D"):
        fov.zero_outside_fov(image_2d, mask[0])
    with pytest.raises(ValueError, match="2-D or 3-D"):
        fov.zero_outside_fov(np.zeros((4, 8, 3, 1), dtype=np.uint8), mask)


def test_resize_image_and_mask_syncs_shapes_and_mask_values():
    image = np.full((20, 30, 3), 123, dtype=np.uint8)
    mask = np.zeros((20, 30), dtype=np.uint8)
    mask[:, :15] = 255

    small_image, small_mask = fov.resize_image_and_mask(image, mask, 15, 10)
    assert small_image.shape == (10, 15, 3)
    assert small_mask.shape == (10, 15)
    assert small_mask.dtype == np.uint8
    assert set(np.unique(small_mask)).issubset({0, 255})
    assert np.all(small_image == 123)
    assert np.all(small_mask[:, 0] == 255)
    assert np.all(small_mask[:, -1] == 0)

    large_image, large_mask = fov.resize_image_and_mask(image, mask, 60, 40)
    assert large_image.shape == (40, 60, 3)
    assert large_mask.shape == (40, 60)
    assert set(np.unique(large_mask)).issubset({0, 255})
    assert np.all(large_mask[:, 0] == 255)
    assert np.all(large_mask[:, -1] == 0)

    gray_image, gray_mask = fov.resize_image_and_mask(image[:, :, 0], mask, 15, 10)
    assert gray_image.shape == (10, 15)
    assert gray_mask.shape == (10, 15)

    with pytest.raises(ValueError, match="positive"):
        fov.resize_image_and_mask(image, mask, 0, 10)
    with pytest.raises(ValueError, match="does not match"):
        fov.resize_image_and_mask(image, mask[:19], 15, 10)
    with pytest.raises(ValueError, match="does not match"):
        fov.resize_image_and_mask(image, mask[0], 15, 10)
    with pytest.raises(ValueError, match="2-D or 3-D"):
        fov.resize_image_and_mask(np.zeros((1, 20, 30, 3), dtype=np.uint8), mask, 15, 10)


def test_fire_fov_mask_threshold_size_and_empty_errors(tmp_path):
    layout = DatasetLayout(tmp_path)
    save_array(layout.fire_mask_path, np.array([[0, 127], [128, 255]], dtype=np.uint8))
    mask = fov.fire_fov_mask(layout)
    assert mask.dtype == np.uint8
    assert mask.tolist() == [[0, 0], [255, 255]]

    matching_image = tmp_path / "matching.png"
    mismatched_image = tmp_path / "mismatched.png"
    save_array(matching_image, np.zeros((2, 2, 3), dtype=np.uint8))
    save_array(mismatched_image, np.zeros((3, 2, 3), dtype=np.uint8))
    np.testing.assert_array_equal(fov.fire_fov_mask(layout, matching_image), mask)
    with pytest.raises(ValueError, match="does not match"):
        fov.fire_fov_mask(layout, mismatched_image)

    save_array(layout.fire_mask_path, np.zeros((2, 2), dtype=np.uint8))
    with pytest.raises(ValueError, match="no foreground"):
        fov.fire_fov_mask(layout)


def test_vistel_fov_mask_fills_retinal_circle():
    rgb = fundus_image(64, 64)
    mask = fov.vistel_fov_mask(rgb)
    assert mask.shape == (64, 64)
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)).issubset({0, 255})
    assert mask[32, 32] == 255
    assert np.all(mask[0, 0] == 0)
    assert 0.4 < mask.mean() / 255.0 < 0.8

    component_count, _ = cv2.connectedComponents(mask)
    assert component_count - 1 == 1

    with pytest.raises(ValueError, match="RGB"):
        fov.vistel_fov_mask(np.zeros((64, 64), dtype=np.uint8))
    with pytest.raises(ValueError, match="empty"):
        fov.vistel_fov_mask(np.zeros((64, 64, 3), dtype=np.uint8))


def test_get_fov_mask_dispatch(tiny_dataset):
    layout = DatasetLayout(tiny_dataset)
    fire_mask = fov.get_fov_mask(layout, "FIRE")
    assert fire_mask.shape == (64, 64)
    assert set(np.unique(fire_mask)).issubset({0, 255})

    with pytest.raises(ValueError, match="unknown dataset"):
        fov.get_fov_mask(layout, "Other")
    with pytest.raises(ValueError, match="image_path is required"):
        fov.get_fov_mask(layout, "Vistel")

    photo_path = layout.vistel_image("reference", VISTEL_REFERENCE_IMAGES[0])
    actual = fov.get_fov_mask(layout, "Vistel", image_path=photo_path)
    expected = fov.vistel_fov_mask(read_rgb(photo_path))
    np.testing.assert_array_equal(actual, expected)


def test_mask_summary():
    mask = np.zeros((4, 5), dtype=np.uint8)
    mask[1:3, 2:4] = 255
    summary = fov.mask_summary(mask)
    assert summary == {"bbox": [2, 1, 4, 3], "foreground_ratio": 0.2}

    with pytest.raises(ValueError):
        fov.mask_summary(np.zeros((4, 5), dtype=np.uint8))
    with pytest.raises(ValueError):
        fov.mask_summary(np.zeros((4,), dtype=np.uint8))
