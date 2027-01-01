from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from preprocess.common.meta import (
    build_geometry_meta,
    dumps_compact,
    fmt_number,
    prepare_output_dir,
    write_json,
    write_npy,
    write_png,
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (2.0, "2"),
        (2.5, "2.5"),
        (0.0, "0"),
        (-3.0, "-3"),
        (0.1234564, "0.123456"),
        (1.23456789, "1.234568"),
    ],
)
def test_fmt_number(value, expected):
    assert fmt_number(value) == expected


def test_write_json_is_sorted_utf8_and_newline_terminated(tmp_path):
    data = {"b": 1, "a": {"中文": "值"}, "items": [1, 2]}
    path = tmp_path / "nested" / "x.json"
    write_json(path, data)
    text = path.read_text(encoding="utf-8")
    expected = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    assert text == expected
    assert text.endswith("\n")
    assert "中文" in text


def test_dumps_compact():
    assert dumps_compact({"b": 1, "a": "中"}) == '{"a":"中","b":1}'


def test_prepare_output_dir_creates_and_reuses(tmp_path):
    target = tmp_path / "variant"
    params = {"mode": "green", "size": 32, "nested": {"b": 2, "a": 1}}

    result = prepare_output_dir(target, params)
    assert result == target
    params_path = target / "params.json"
    assert json.loads(params_path.read_text(encoding="utf-8")) == params
    before = params_path.read_bytes()

    assert prepare_output_dir(target, params) == target
    assert params_path.read_bytes() == before


def test_prepare_output_dir_existing_directory_without_params(tmp_path):
    target = tmp_path / "existing"
    target.mkdir()
    (target / "keep.txt").write_text("keep", encoding="utf-8")

    prepare_output_dir(target, {"a": 1})

    assert (target / "params.json").is_file()
    assert (target / "keep.txt").read_text(encoding="utf-8") == "keep"


def test_prepare_output_dir_conflict_does_not_overwrite(tmp_path):
    target = tmp_path / "variant"
    prepare_output_dir(target, {"size": 32})
    params_path = target / "params.json"
    before = params_path.read_bytes()

    with pytest.raises(ValueError, match="params.json"):
        prepare_output_dir(target, {"size": 64})

    assert params_path.read_bytes() == before


def test_write_png_roundtrip_and_validation(tmp_path):
    gray = np.arange(12, dtype=np.uint8).reshape(3, 4)
    rgb = np.zeros((2, 3, 3), dtype=np.uint8)
    rgb[..., 0] = 10
    rgb[..., 1] = 20
    rgb[..., 2] = 30

    gray_path = tmp_path / "out" / "gray.png"
    rgb_path = tmp_path / "out" / "rgb.png"
    write_png(gray_path, gray)
    write_png(rgb_path, rgb)

    assert np.array_equal(np.asarray(Image.open(gray_path)), gray)
    assert np.array_equal(np.asarray(Image.open(rgb_path)), rgb)

    with pytest.raises(TypeError, match="uint8"):
        write_png(tmp_path / "bad.png", np.zeros((2, 2), dtype=np.float32))

    with pytest.raises(ValueError, match="PNG"):
        write_png(tmp_path / "bad_shape.png", np.zeros((2, 2, 4), dtype=np.uint8))


def test_write_npy_roundtrip(tmp_path):
    array = (np.arange(12, dtype=np.float32) - 5).reshape(3, 4)
    path = tmp_path / "nested" / "image.npy"
    write_npy(path, array)
    assert path.is_file()
    loaded = np.load(path, allow_pickle=False)
    assert loaded.dtype == np.float32
    np.testing.assert_array_equal(loaded, array)


def test_build_geometry_meta_contains_consistent_geometry():
    meta = build_geometry_meta(
        dataset="FIRE",
        image_id="A01_1",
        source_split="reference",
        split="train",
        original_width=100,
        original_height=80,
        fov_bbox=(10, 10, 90, 70),
        crop_box=(5, 5, 95, 75),
        output_width=64,
        output_height=32,
        operation_order=["fov_mask", "crop", "resize"],
        landmarks_path="origin_dataset/FIRE/Ground Truth/control_points_A01_1_2.txt",
        vessel_path="",
        extra={"feature_class": "keypoint"},
    )

    assert meta == {
        "dataset": "FIRE",
        "image_id": "A01_1",
        "source_split": "reference",
        "split": "train",
        "original_width": 100,
        "original_height": 80,
        "fov_bbox": [10, 10, 90, 70],
        "crop_box": [5, 5, 95, 75],
        "output_width": 64,
        "output_height": 32,
        "scale_x": meta["scale_x"],
        "scale_y": meta["scale_y"],
        "operation_order": ["fov_mask", "crop", "resize"],
        "landmarks_path": "origin_dataset/FIRE/Ground Truth/control_points_A01_1_2.txt",
        "vessel_path": "",
        "feature_class": "keypoint",
    }
    assert meta["scale_x"] == pytest.approx(64 / 90)
    assert meta["scale_y"] == pytest.approx(32 / 70)


def test_build_geometry_meta_defaults_and_extra_validation():
    default_meta = build_geometry_meta(
        dataset="Vistel",
        image_id="vistel001_left_1",
        source_split="reference",
        split="val",
        original_width=64,
        original_height=64,
        fov_bbox=(4, 4, 60, 60),
        crop_box=(0, 0, 64, 64),
        output_width=32,
        output_height=32,
        operation_order=["crop"],
    )
    assert default_meta["landmarks_path"] == ""
    assert default_meta["vessel_path"] == ""

    kwargs = {
        "dataset": "FIRE",
        "image_id": "A01_1",
        "source_split": "reference",
        "split": "train",
        "original_width": 10,
        "original_height": 10,
        "fov_bbox": (1, 1, 9, 9),
        "crop_box": (1, 1, 9, 9),
        "output_width": 4,
        "output_height": 4,
        "operation_order": ["crop"],
    }
    with pytest.raises(ValueError, match="重名"):
        build_geometry_meta(**kwargs, extra={"dataset": "other"})
    with pytest.raises(ValueError, match="4 个整数"):
        build_geometry_meta(**{**kwargs, "fov_bbox": (1, 1, 9)})
    with pytest.raises(ValueError, match="4 个整数"):
        build_geometry_meta(**{**kwargs, "crop_box": (1, 1, 9)})
    with pytest.raises(ValueError, match="超出"):
        build_geometry_meta(**{**kwargs, "crop_box": (1, 1, 11, 9)})
    with pytest.raises(ValueError, match="超出"):
        build_geometry_meta(**{**kwargs, "crop_box": (1, 1, 1, 9)})
    with pytest.raises(ValueError, match="正整数"):
        build_geometry_meta(**{**kwargs, "output_width": 0})
    with pytest.raises(ValueError, match="正整数"):
        build_geometry_meta(**{**kwargs, "output_height": -1})
