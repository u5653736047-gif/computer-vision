from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("cv2")

from _support import (  # noqa: E402
    VISTEL_REFERENCE_IMAGES,
    fov_mask_image,
    save_array,
    vessel_image,
)
from preprocess.common import fov, vessel  # noqa: E402
from preprocess.common.io_fundus import ImageIOError, read_gray  # noqa: E402
from preprocess.common.paths import DatasetLayout  # noqa: E402


def test_binarize_vessel_map_threshold_is_strict():
    gray = np.array([[127, 128], [0, 255]], dtype=np.uint8)
    binary = vessel.binarize_vessel_map(gray)
    assert binary.dtype == np.uint8
    assert binary.tolist() == [[0, 255], [0, 255]]

    custom = vessel.binarize_vessel_map(np.array([[200, 201], [0, 255]], dtype=np.uint8), threshold=200)
    assert custom.tolist() == [[0, 255], [0, 255]]

    with pytest.raises(ValueError):
        vessel.binarize_vessel_map(np.zeros((2, 2, 1), dtype=np.uint8))
    with pytest.raises(ValueError):
        vessel.binarize_vessel_map(gray, threshold=-1)
    with pytest.raises(ValueError):
        vessel.binarize_vessel_map(gray, threshold=255)


def test_load_vistel_vessel_and_missing_file_errors(tiny_dataset):
    layout = DatasetLayout(tiny_dataset)
    image_id = VISTEL_REFERENCE_IMAGES[0]
    gray, binary = vessel.load_vistel_vessel(layout, "reference", image_id)
    assert gray.shape == (64, 64)
    assert binary.shape == (64, 64)
    assert binary.dtype == np.uint8
    assert set(np.unique(binary)).issubset({0, 255})
    np.testing.assert_array_equal(gray, read_gray(layout.vistel_vessel("reference", image_id)))
    assert binary.any()

    other_id = VISTEL_REFERENCE_IMAGES[1]
    layout.vistel_image("reference", image_id).unlink()
    with pytest.raises(ImageIOError):
        vessel.load_vistel_vessel(layout, "reference", image_id)

    layout.vistel_vessel("reference", other_id).unlink()
    with pytest.raises(ImageIOError):
        vessel.load_vistel_vessel(layout, "reference", other_id)


def test_load_vistel_vessel_rejects_mismatched_sizes(tiny_dataset):
    layout = DatasetLayout(tiny_dataset)
    image_id = VISTEL_REFERENCE_IMAGES[0]
    save_array(layout.vistel_vessel("reference", image_id), np.zeros((32, 32), dtype=np.uint8))
    with pytest.raises(ValueError, match="不一致"):
        vessel.load_vistel_vessel(layout, "reference", image_id)


def test_get_vessel_maps_dispatch(tiny_dataset):
    layout = DatasetLayout(tiny_dataset)
    assert vessel.get_vessel_maps(layout, "FIRE", "reference", "A01_1") is None

    image_id = VISTEL_REFERENCE_IMAGES[0]
    gray, binary = vessel.get_vessel_maps(layout, "Vistel", "reference", image_id)
    assert gray.shape == (64, 64)
    assert binary.shape == (64, 64)

    with pytest.raises(ValueError, match="未知数据集"):
        vessel.get_vessel_maps(layout, "Other", "reference", image_id)


def test_resize_vessel_maps_matches_sizes_and_types():
    gray = np.zeros((12, 16), dtype=np.uint8)
    gray[2:6, 3:10] = 210
    binary = vessel.binarize_vessel_map(gray)

    resized_gray, resized_binary = vessel.resize_vessel_maps(gray, binary, 8, 6)
    assert resized_gray.shape == (6, 8)
    assert resized_binary.shape == (6, 8)
    assert resized_gray.dtype == np.uint8
    assert resized_binary.dtype == np.uint8
    assert set(np.unique(resized_binary)).issubset({0, 255})

    with pytest.raises(ValueError, match="不一致"):
        vessel.resize_vessel_maps(gray, binary[:, :-1], 8, 6)
    with pytest.raises(ValueError, match="二维"):
        vessel.resize_vessel_maps(gray[0], binary[0], 8, 6)


def test_transform_vistel_with_vessel_uses_same_box_for_all_arrays():
    image = fov_mask_image(16, 16)  # 灰度占位，后续只做裁剪缩放
    image = np.stack([image, image, image], axis=-1)
    mask = image[:, :, 0].copy()
    vessel_gray = vessel_image(16, 16)
    bbox = fov.mask_bbox(mask)

    result = vessel.transform_vistel_with_vessel(
        image, mask, vessel_gray, bbox, margin=2, width=8, height=8
    )
    assert set(result) == {"image", "fov_mask", "vessel_gray", "vessel_mask", "crop_box"}

    cropped_image, cropped_mask, box = fov.crop_image_and_mask(image, mask, bbox, margin=2)
    expected_image, expected_mask = fov.resize_image_and_mask(cropped_image, cropped_mask, 8, 8)
    cropped_vessel = fov.crop_array(vessel_gray, box)
    cropped_binary = vessel.binarize_vessel_map(cropped_vessel)
    expected_gray, expected_binary = vessel.resize_vessel_maps(cropped_vessel, cropped_binary, 8, 8)

    assert result["crop_box"] == box
    np.testing.assert_array_equal(result["image"], expected_image)
    np.testing.assert_array_equal(result["fov_mask"], expected_mask)
    np.testing.assert_array_equal(result["vessel_gray"], expected_gray)
    np.testing.assert_array_equal(result["vessel_mask"], expected_binary)
    assert set(np.unique(result["vessel_mask"])).issubset({0, 255})

    with pytest.raises(ValueError, match="不一致"):
        vessel.transform_vistel_with_vessel(
            image, mask, vessel_gray[:-1], bbox, margin=2, width=8, height=8
        )
