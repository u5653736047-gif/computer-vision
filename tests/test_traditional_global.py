from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("cv2")

from preprocess.common.io_fundus import read_gray  # noqa: E402
from preprocess.common.manifest import load_manifest  # noqa: E402


def test_build_variant_name_for_all_modes(global_script):
    assert global_script.build_variant_name("green_clahe", 384, 2.0, 8, 16) == (
        "green_clahe_size384_clip2_grid8_m16_area"
    )
    assert global_script.build_variant_name("green_raw", 384, 2.0, 8, 16) == (
        "green_raw_size384_m16_area"
    )
    assert global_script.build_variant_name("green_zscore", 384, 2.0, 8, 16) == (
        "green_zscore_size384_m16_area"
    )
    with pytest.raises(ValueError, match="未知模式"):
        global_script.build_variant_name("lab", 384, 2.0, 8, 16)


def test_operation_order_and_params_for_all_modes(global_script):
    assert global_script._operation_order("green_raw") == [
        "fov_mask",
        "crop_by_fov_bbox_with_margin",
        "resize_fixed_size",
        "zero_outside_fov",
    ]
    assert global_script._operation_order("green_clahe") == [
        "fov_mask",
        "crop_by_fov_bbox_with_margin",
        "resize_fixed_size",
        "zero_outside_fov",
        "clahe_green_masked",
        "zero_outside_fov_after_clahe",
    ]
    assert global_script._operation_order("green_zscore") == [
        "fov_mask",
        "crop_by_fov_bbox_with_margin",
        "resize_fixed_size",
        "zero_outside_fov",
        "zscore_inside_fov",
    ]

    clahe = global_script.build_params("green_clahe", 384, 2.0, 8, 16)
    assert clahe["feature_class"] == "global"
    assert clahe["mode"] == "green_clahe"
    assert clahe["size"] == 384
    assert clahe["crop_margin"] == 16
    assert clahe["clip_limit"] == 2.0
    assert clahe["tile_grid"] == 8
    assert clahe["encoding"]["type"] == "png"
    assert clahe["encoding"]["dtype"] == "uint8"
    assert clahe["operation_order"] == global_script._operation_order("green_clahe")
    assert clahe["mask_config"]["vistel_threshold"] == 15

    raw = global_script.build_params("green_raw", 384, 2.0, 8, 16)
    assert raw["mode"] == "green_raw"
    assert "clip_limit" not in raw
    assert "tile_grid" not in raw
    assert raw["encoding"]["type"] == "png"

    zscore = global_script.build_params("green_zscore", 384, 2.0, 8, 16)
    assert zscore["mode"] == "green_zscore"
    assert zscore["encoding"]["type"] == "npy"
    assert zscore["encoding"]["dtype"] == "float32"
    assert "zscore_inside_fov" in zscore["operation_order"]


def test_zscore_inside_fov_numeric_example(global_script):
    green = np.array([[10, 20], [30, 40]], dtype=np.uint8)
    mask = np.array([[255, 255], [0, 0]], dtype=np.uint8)
    original = green.copy()

    result, mean, std = global_script.zscore_inside_fov(green, mask)
    assert result.dtype == np.float32
    assert result.shape == green.shape
    assert mean == pytest.approx(15.0)
    assert std == pytest.approx(5.0)
    np.testing.assert_allclose(result[0], [-1.0, 1.0])
    assert np.all(result[1] == 0.0)
    np.testing.assert_array_equal(green, original)


def test_zscore_inside_fov_constant_and_validation(global_script):
    green = np.full((3, 4), 5, dtype=np.uint8)
    mask = np.ones((3, 4), dtype=np.uint8) * 255
    result, mean, std = global_script.zscore_inside_fov(green, mask)
    assert mean == 5.0
    assert std == 1.0
    assert np.all(result == 0.0)

    with pytest.raises(ValueError, match="不一致"):
        global_script.zscore_inside_fov(green, mask[:2])
    with pytest.raises(ValueError, match="前景"):
        global_script.zscore_inside_fov(green, np.zeros_like(mask))


def test_apply_clahe_global(global_script):
    green = np.tile(np.arange(16, dtype=np.uint8) * 10, (16, 1))
    enhanced = global_script.apply_clahe(green, 2.0, 4)
    assert enhanced.shape == green.shape
    assert enhanced.dtype == np.uint8
    np.testing.assert_array_equal(enhanced, global_script.apply_clahe(green, 2.0, 4))
    constant = np.full((8, 8), 0, dtype=np.uint8)
    constant_result = global_script.apply_clahe(constant, 2.0, 4)
    assert constant_result.shape == constant.shape
    assert constant_result.dtype == np.uint8


def test_select_rows_filters_and_limits(global_script):
    rows = [
        {"dataset": "FIRE", "source_split": "reference", "image_id": "f-ref-1"},
        {"dataset": "FIRE", "source_split": "test", "image_id": "f-test-1"},
        {"dataset": "Vistel", "source_split": "reference", "image_id": "v-ref-1"},
        {"dataset": "Vistel", "source_split": "test", "image_id": "v-test-1"},
    ]
    assert [row["image_id"] for row in global_script.select_rows(rows, "FIRE", "all", 0)] == [
        "f-ref-1", "f-test-1"
    ]
    assert [row["image_id"] for row in global_script.select_rows(rows, "all", "test", 0)] == [
        "f-test-1", "v-test-1"
    ]
    assert [row["image_id"] for row in global_script.select_rows(rows, "all", "all", 3)] == [
        "f-ref-1", "f-test-1", "v-ref-1"
    ]


def test_main_green_zscore_outputs(manifested_layout, global_script, capsys):
    layout = manifested_layout
    code = global_script.main(
        [
            "--dataset-root", str(layout.root),
            "--dataset", "FIRE",
            "--source-split", "reference",
            "--limit", "1",
            "--mode", "green_zscore",
            "--size", "32",
            "--margin", "4",
        ]
    )
    output = capsys.readouterr().out
    assert code == 0
    assert "green_zscore_size32_m4_area" in output

    variant_dir = layout.traditional_variant_dir("global", "green_zscore_size32_m4_area")
    selected = global_script.select_rows(load_manifest(layout), "FIRE", "reference", 1)
    image_id = selected[0]["image_id"]
    base = variant_dir / "FIRE" / "reference"
    npy_path = base / "images" / f"{image_id}.npy"
    mask_path = base / "masks" / f"{image_id}.png"
    meta_path = base / "meta" / f"{image_id}.json"
    assert npy_path.is_file()
    assert not (base / "images" / f"{image_id}.png").exists()
    assert mask_path.is_file()
    assert meta_path.is_file()
    assert (variant_dir / "params.json").is_file()

    z = np.load(npy_path, allow_pickle=False)
    mask = read_gray(mask_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert z.dtype == np.float32
    assert z.shape == (32, 32)
    assert mask.shape == (32, 32)
    assert set(np.unique(mask)).issubset({0, 255})
    inside = mask > 0
    assert np.all(z[~inside] == 0.0)
    assert np.mean(z[inside].astype(np.float64)) == pytest.approx(0.0, abs=1e-4)
    assert np.std(z[inside].astype(np.float64)) == pytest.approx(1.0, abs=1e-4)
    assert meta["files"]["image"] == f"images/{image_id}.npy"
    assert meta["files"]["mask"] == f"masks/{image_id}.png"
    assert meta["operation_order"] == global_script._operation_order("green_zscore")
    assert meta["zscore"]["ddof"] == 0
    assert meta["zscore"]["std"] > 0
    assert meta["mode"] == "green_zscore"

    params = json.loads((variant_dir / "params.json").read_text(encoding="utf-8"))
    assert params == global_script.build_params("green_zscore", 32, 2.0, 8, 4)


@pytest.mark.parametrize(
    ("mode", "variant_name", "clip_limit"),
    [
        ("green_raw", "green_raw_size30_m4_area", None),
        ("green_clahe", "green_clahe_size30_clip2_grid8_m4_area", 2.0),
    ],
)
def test_main_png_modes(manifested_layout, global_script, capsys, mode, variant_name, clip_limit):
    layout = manifested_layout
    code = global_script.main(
        [
            "--dataset-root", str(layout.root),
            "--dataset", "FIRE",
            "--source-split", "reference",
            "--limit", "1",
            "--mode", mode,
            "--size", "30",
            "--margin", "4",
        ]
    )
    assert code == 0
    variant_dir = layout.traditional_variant_dir("global", variant_name)
    selected = global_script.select_rows(load_manifest(layout), "FIRE", "reference", 1)
    image_id = selected[0]["image_id"]
    base = variant_dir / "FIRE" / "reference"
    image_path = base / "images" / f"{image_id}.png"
    mask_path = base / "masks" / f"{image_id}.png"
    meta_path = base / "meta" / f"{image_id}.json"
    for path in (image_path, mask_path, meta_path):
        assert path.is_file()

    image = read_gray(image_path)
    mask = read_gray(mask_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert image.shape == mask.shape == (30, 30)
    assert set(np.unique(mask)).issubset({0, 255})
    assert np.all(image[mask == 0] == 0)
    assert meta["mode"] == mode
    assert meta["feature_class"] == "global"
    assert meta["image_id"] == image_id
    params = json.loads((variant_dir / "params.json").read_text(encoding="utf-8"))
    assert params["mode"] == mode
    if clip_limit is not None:
        assert params["clip_limit"] == clip_limit


def test_main_handles_vistel_branch(manifested_layout, global_script):
    layout = manifested_layout
    code = global_script.main(
        [
            "--dataset-root", str(layout.root),
            "--dataset", "Vistel",
            "--source-split", "test",
            "--limit", "1",
            "--mode", "green_raw",
            "--size", "30",
            "--margin", "4",
        ]
    )
    assert code == 0
    selected = global_script.select_rows(load_manifest(layout), "Vistel", "test", 1)
    image_id = selected[0]["image_id"]
    variant_dir = layout.traditional_variant_dir("global", "green_raw_size30_m4_area")
    base = variant_dir / "Vistel" / "test"
    assert (base / "images" / f"{image_id}.png").is_file()
    meta = json.loads((base / "meta" / f"{image_id}.json").read_text(encoding="utf-8"))
    assert "Vistel computed" in meta["mask_source"]


def test_main_is_deterministic(manifested_layout, global_script, capsys):
    layout = manifested_layout
    args = [
        "--dataset-root", str(layout.root),
        "--dataset", "FIRE",
        "--source-split", "reference",
        "--limit", "1",
        "--mode", "green_zscore",
        "--size", "32",
        "--margin", "4",
    ]
    assert global_script.main(args) == 0
    base = layout.traditional_variant_dir("global", "green_zscore_size32_m4_area") / "FIRE" / "reference"
    npy_path = base / "images" / "A01_1.npy"
    first = np.load(npy_path, allow_pickle=False).copy()
    first_mask = read_gray(base / "masks" / "A01_1.png")
    first_meta = (base / "meta" / "A01_1.json").read_text(encoding="utf-8")
    capsys.readouterr()

    assert global_script.main(args) == 0
    second = np.load(npy_path, allow_pickle=False)
    second_mask = read_gray(base / "masks" / "A01_1.png")
    second_meta = (base / "meta" / "A01_1.json").read_text(encoding="utf-8")
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first_mask, second_mask)
    assert first_meta == second_meta


def test_params_conflict_is_rejected(manifested_layout, global_script, capsys):
    layout = manifested_layout
    args = [
        "--dataset-root", str(layout.root),
        "--dataset", "FIRE",
        "--source-split", "reference",
        "--limit", "1",
        "--mode", "green_raw",
        "--size", "32",
        "--margin", "4",
    ]
    assert global_script.main(args) == 0
    variant_dir = layout.traditional_variant_dir("global", "green_raw_size32_m4_area")
    image_path = variant_dir / "FIRE" / "reference" / "images" / "A01_1.png"
    before = image_path.read_bytes()

    params_path = variant_dir / "params.json"
    params = json.loads(params_path.read_text(encoding="utf-8"))
    params["size"] = 99
    params_path.write_text(json.dumps(params, indent=2) + "\n", encoding="utf-8")
    capsys.readouterr()

    assert global_script.main(args) == 1
    assert "params.json" in capsys.readouterr().out
    assert image_path.read_bytes() == before


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--size", "0"],
        ["--clip-limit", "0"],
        ["--tile-grid", "0"],
        ["--margin", "-1"],
        ["--limit", "-1"],
    ],
)
def test_invalid_cli_arguments(manifested_layout, global_script, capsys, extra_args):
    layout = manifested_layout
    code = global_script.main(["--dataset-root", str(layout.root), *extra_args])
    output = capsys.readouterr().out
    assert code == 1
    assert "参数非法" in output


def test_invalid_mode_is_rejected_by_argparse(manifested_layout, global_script):
    with pytest.raises(SystemExit) as exc_info:
        global_script.main(["--dataset-root", str(manifested_layout.root), "--mode", "lab"])
    assert exc_info.value.code == 2


def test_missing_dataset_layout_reports_error(tmp_path, global_script, capsys):
    code = global_script.main(["--dataset-root", str(tmp_path / "missing")])
    output = capsys.readouterr().out
    assert code == 1
    assert "Missing:" in output
