from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("cv2")

from preprocess.common.io_fundus import read_gray  # noqa: E402
from preprocess.common.manifest import load_manifest  # noqa: E402


def test_target_size_keeps_aspect_ratio_and_long_side(keypoint_script):
    assert keypoint_script.target_size(100, 50, 1024) == (1024, 512)
    assert keypoint_script.target_size(50, 100, 1024) == (512, 1024)
    assert keypoint_script.target_size(10, 10, 64) == (64, 64)
    assert keypoint_script.target_size(3, 10, 4) == (1, 4)
    assert keypoint_script.target_size(1, 1000, 1) == (1, 1)

    for width, height, long_side in ((0, 10, 5), (10, 0, 5), (10, 10, 0), (-1, 10, 5)):
        with pytest.raises(ValueError, match="尺寸参数必须为正"):
            keypoint_script.target_size(width, height, long_side)


def test_build_variant_name_and_params(keypoint_script):
    variant = keypoint_script.build_variant_name(512, 2.0, 8, 16)
    assert variant == "green_clahe_long512_clip2_grid8_m16_area"
    assert keypoint_script.build_variant_name(1280, 2.5, 8, 0) == "green_clahe_long1280_clip2.5_grid8_m0_area"

    params = keypoint_script.build_params(512, 2.0, 8, 16)
    assert params["feature_class"] == "keypoint"
    assert params["mode"] == "green_clahe"
    assert params["long_side"] == 512
    assert params["clip_limit"] == 2.0
    assert params["tile_grid"] == 8
    assert params["crop_margin"] == 16
    assert params["interpolation"] == "area"
    assert params["zero_outside_fov"] is True
    assert params["clahe_applied"] is True
    assert params["operation_order"] == keypoint_script.OPERATION_ORDER
    assert params["outputs"] == ["images", "green", "masks", "meta"]
    assert params["mask_config"]["vistel_threshold"] == 15
    assert params["mask_config"]["close_kernel_ratio"] == 0.01
    assert params["mask_config"]["min_close_kernel"] == 5


def test_select_rows_filters_and_limits(keypoint_script):
    rows = [
        {"dataset": "FIRE", "source_split": "reference", "image_id": "f-ref-1"},
        {"dataset": "FIRE", "source_split": "test", "image_id": "f-test-1"},
        {"dataset": "Vistel", "source_split": "reference", "image_id": "v-ref-1"},
        {"dataset": "Vistel", "source_split": "test", "image_id": "v-test-1"},
    ]
    assert [row["image_id"] for row in keypoint_script.select_rows(rows, "all", "all", 0)] == [
        "f-ref-1", "f-test-1", "v-ref-1", "v-test-1"
    ]
    assert [row["image_id"] for row in keypoint_script.select_rows(rows, "FIRE", "all", 0)] == [
        "f-ref-1", "f-test-1"
    ]
    assert [row["image_id"] for row in keypoint_script.select_rows(rows, "all", "reference", 0)] == [
        "f-ref-1", "v-ref-1"
    ]
    assert [row["image_id"] for row in keypoint_script.select_rows(rows, "all", "all", 2)] == [
        "f-ref-1", "f-test-1"
    ]
    assert [row["image_id"] for row in keypoint_script.select_rows(rows, "Vistel", "test", 5)] == [
        "v-test-1"
    ]


def test_apply_clahe_shape_dtype_and_determinism(keypoint_script):
    green = np.tile((np.arange(16, dtype=np.uint8) * 10), (16, 1))
    enhanced = keypoint_script.apply_clahe(green, 2.0, 4)
    assert enhanced.shape == green.shape
    assert enhanced.dtype == np.uint8
    np.testing.assert_array_equal(enhanced, keypoint_script.apply_clahe(green, 2.0, 4))
    zeros = np.zeros((16, 16), dtype=np.uint8)
    zero_result = keypoint_script.apply_clahe(zeros, 2.0, 4)
    assert zero_result.shape == zeros.shape
    assert zero_result.dtype == np.uint8


def test_main_generates_keypoint_outputs(manifested_layout, keypoint_script, capsys):
    layout = manifested_layout
    code = keypoint_script.main(
        [
            "--dataset-root", str(layout.root),
            "--dataset", "FIRE",
            "--source-split", "reference",
            "--limit", "1",
            "--long-side", "32",
            "--clip-limit", "2.0",
            "--tile-grid", "4",
            "--margin", "4",
        ]
    )
    output = capsys.readouterr().out
    assert code == 0
    variant = "green_clahe_long32_clip2_grid4_m4_area"
    assert variant in output

    variant_dir = layout.traditional_variant_dir("keypoint", variant)
    assert (variant_dir / "params.json").is_file()
    selected = keypoint_script.select_rows(load_manifest(layout), "FIRE", "reference", 1)
    image_id = selected[0]["image_id"]
    base = variant_dir / "FIRE" / "reference"
    image_path = base / "images" / f"{image_id}.png"
    green_path = base / "green" / f"{image_id}.png"
    mask_path = base / "masks" / f"{image_id}.png"
    meta_path = base / "meta" / f"{image_id}.json"
    for path in (image_path, green_path, mask_path, meta_path):
        assert path.is_file()
    assert not (base / "images" / "A02_1.png").exists()

    enhanced = read_gray(image_path)
    green = read_gray(green_path)
    mask = read_gray(mask_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    assert enhanced.shape == green.shape == mask.shape
    assert enhanced.shape == (meta["output_height"], meta["output_width"])
    assert max(enhanced.shape) == 32
    assert set(np.unique(mask)).issubset({0, 255})
    assert np.all(green[mask == 0] == 0)
    assert np.all(enhanced[mask == 0] == 0)
    assert meta["feature_class"] == "keypoint"
    assert meta["variant"] == variant
    assert meta["image_id"] == image_id
    assert meta["dataset"] == "FIRE"
    assert meta["source_split"] == "reference"
    assert meta["split"] in {"train", "val"}
    assert "FIRE shared mask" in meta["mask_source"]
    assert meta["operation_order"] == keypoint_script.OPERATION_ORDER
    assert meta["files"]["enhanced"] == f"images/{image_id}.png"
    assert meta["files"]["green"] == f"green/{image_id}.png"
    assert meta["files"]["mask"] == f"masks/{image_id}.png"
    x0, y0, x1, y1 = meta["crop_box"]
    assert meta["scale_x"] == pytest.approx(meta["output_width"] / (x1 - x0))
    assert meta["scale_y"] == pytest.approx(meta["output_height"] / (y1 - y0))

    params = json.loads((variant_dir / "params.json").read_text(encoding="utf-8"))
    assert params == keypoint_script.build_params(32, 2.0, 4, 4)


def test_main_handles_vistel_branch(manifested_layout, keypoint_script, capsys):
    layout = manifested_layout
    code = keypoint_script.main(
        [
            "--dataset-root", str(layout.root),
            "--dataset", "Vistel",
            "--source-split", "test",
            "--limit", "1",
            "--long-side", "40",
            "--tile-grid", "4",
            "--margin", "4",
        ]
    )
    assert code == 0
    variant = "green_clahe_long40_clip2_grid4_m4_area"
    variant_dir = layout.traditional_variant_dir("keypoint", variant)
    selected = keypoint_script.select_rows(load_manifest(layout), "Vistel", "test", 1)
    image_id = selected[0]["image_id"]
    base = variant_dir / "Vistel" / "test"
    meta = json.loads((base / "meta" / f"{image_id}.json").read_text(encoding="utf-8"))
    assert max(read_gray(base / "images" / f"{image_id}.png").shape) == 40
    assert "Vistel computed" in meta["mask_source"]


def test_main_is_deterministic(manifested_layout, keypoint_script, capsys):
    layout = manifested_layout
    args = [
        "--dataset-root", str(layout.root),
        "--dataset", "FIRE",
        "--source-split", "reference",
        "--limit", "1",
        "--long-side", "32",
        "--tile-grid", "4",
        "--margin", "4",
    ]
    assert keypoint_script.main(args) == 0
    base = layout.traditional_variant_dir("keypoint", "green_clahe_long32_clip2_grid4_m4_area") / "FIRE" / "reference"
    image_id = "A01_1"
    first = (
        read_gray(base / "images" / f"{image_id}.png"),
        read_gray(base / "green" / f"{image_id}.png"),
        read_gray(base / "masks" / f"{image_id}.png"),
        (base / "meta" / f"{image_id}.json").read_text(encoding="utf-8"),
    )
    capsys.readouterr()

    assert keypoint_script.main(args) == 0
    second = (
        read_gray(base / "images" / f"{image_id}.png"),
        read_gray(base / "green" / f"{image_id}.png"),
        read_gray(base / "masks" / f"{image_id}.png"),
        (base / "meta" / f"{image_id}.json").read_text(encoding="utf-8"),
    )
    for left, right in zip(first, second):
        if isinstance(left, np.ndarray):
            np.testing.assert_array_equal(left, right)
        else:
            assert left == right


def test_params_conflict_is_rejected(manifested_layout, keypoint_script, capsys):
    layout = manifested_layout
    args = [
        "--dataset-root", str(layout.root),
        "--dataset", "FIRE",
        "--source-split", "reference",
        "--limit", "1",
        "--long-side", "32",
        "--tile-grid", "4",
        "--margin", "4",
    ]
    assert keypoint_script.main(args) == 0
    variant_dir = layout.traditional_variant_dir("keypoint", "green_clahe_long32_clip2_grid4_m4_area")
    image_path = variant_dir / "FIRE" / "reference" / "images" / "A01_1.png"
    before = image_path.read_bytes()

    params_path = variant_dir / "params.json"
    params = json.loads(params_path.read_text(encoding="utf-8"))
    params["tile_grid"] = 99
    params_path.write_text(json.dumps(params, indent=2) + "\n", encoding="utf-8")
    capsys.readouterr()

    assert keypoint_script.main(args) == 1
    assert "params.json" in capsys.readouterr().out
    assert image_path.read_bytes() == before


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--long-side", "0"],
        ["--clip-limit", "0"],
        ["--tile-grid", "0"],
        ["--margin", "-1"],
        ["--limit", "-1"],
    ],
)
def test_invalid_cli_arguments(manifested_layout, keypoint_script, capsys, extra_args):
    layout = manifested_layout
    code = keypoint_script.main(["--dataset-root", str(layout.root), *extra_args])
    output = capsys.readouterr().out
    assert code == 1
    assert "参数非法" in output


def test_missing_dataset_layout_reports_error(tmp_path, keypoint_script, capsys):
    code = keypoint_script.main(["--dataset-root", str(tmp_path / "missing")])
    output = capsys.readouterr().out
    assert code == 1
    assert "Missing:" in output
