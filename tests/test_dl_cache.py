from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("cv2")

from preprocess.common.manifest import load_manifest  # noqa: E402


def _cache_arrays(meta=None):
    image = np.zeros((4, 5, 3), dtype=np.uint8)
    image[0, 0] = [1, 2, 3]
    green = np.arange(20, dtype=np.uint8).reshape(4, 5)
    mask = np.zeros((4, 5), dtype=np.uint8)
    mask[:2, :3] = 255
    return {
        "image": image,
        "green_clahe": green,
        "fov_mask": mask,
        "meta": {"a": 1, "nested": {"z": 2, "中文": "值"}} if meta is None else meta,
    }


def test_build_params(build_cache_script):
    params = build_cache_script.build_params(512, 16, 2.0, 8)
    assert params["pipeline"] == "dl"
    assert params["cache_kind"] == "offline_deterministic"
    assert params["image_size"] == 512
    assert params["crop_margin"] == 16
    assert params["clip_limit"] == 2.0
    assert params["tile_grid"] == 8
    assert params["vessel_threshold"] == 127
    assert params["cache_keys"]["all"] == ["image", "green_clahe", "fov_mask", "meta_json"]
    assert params["cache_keys"]["Vistel_extra"] == ["vessel_mask"]
    assert params["mask_config"]["vistel_threshold"] == 15


def test_save_cache_npz_roundtrip_and_vessel_key(tmp_path, build_cache_script):
    kwargs = _cache_arrays()
    path = tmp_path / "nested" / "sample.npz"
    build_cache_script.save_cache_npz(path, **kwargs)

    with np.load(path, allow_pickle=False) as data:
        assert set(data.files) == {"image", "green_clahe", "fov_mask", "meta_json"}
        np.testing.assert_array_equal(data["image"], kwargs["image"])
        np.testing.assert_array_equal(data["green_clahe"], kwargs["green_clahe"])
        np.testing.assert_array_equal(data["fov_mask"], kwargs["fov_mask"])
        assert json.loads(data["meta_json"].item()) == kwargs["meta"]

    vessel = np.zeros((4, 5), dtype=np.uint8)
    vessel[0, 0] = 255
    vessel_path = tmp_path / "with_vessel.npz"
    build_cache_script.save_cache_npz(vessel_path, **kwargs, vessel_mask=vessel)
    with np.load(vessel_path, allow_pickle=False) as data:
        assert "vessel_mask" in data.files
        np.testing.assert_array_equal(data["vessel_mask"], vessel)


def test_save_cache_npz_rejects_bad_arrays(tmp_path, build_cache_script):
    cases = []

    bad = _cache_arrays()
    bad["image"] = bad["image"].astype(np.float32)
    cases.append((bad, TypeError, "uint8"))

    bad = _cache_arrays()
    bad["image"] = np.zeros((4, 5), dtype=np.uint8)
    cases.append((bad, ValueError, "image"))

    bad = _cache_arrays()
    bad["green_clahe"] = np.zeros((3, 5), dtype=np.uint8)
    cases.append((bad, ValueError, "green_clahe"))

    bad = _cache_arrays()
    bad["fov_mask"] = np.zeros((3, 5), dtype=np.uint8)
    cases.append((bad, ValueError, "fov_mask"))

    bad = _cache_arrays()
    bad["vessel_mask"] = np.zeros((4, 5), dtype=np.float32)
    cases.append((bad, ValueError, "vessel_mask"))

    bad = _cache_arrays()
    bad["vessel_mask"] = np.zeros((3, 5), dtype=np.uint8)
    cases.append((bad, ValueError, "vessel_mask"))

    for index, (kwargs, exception, match) in enumerate(cases):
        with pytest.raises(exception, match=match):
            build_cache_script.save_cache_npz(tmp_path / f"bad_{index}.npz", **kwargs)


def test_select_rows_filters_and_limits(build_cache_script):
    rows = [
        {"dataset": "FIRE", "source_split": "reference", "image_id": "f-ref-1"},
        {"dataset": "FIRE", "source_split": "test", "image_id": "f-test-1"},
        {"dataset": "Vistel", "source_split": "reference", "image_id": "v-ref-1"},
        {"dataset": "Vistel", "source_split": "test", "image_id": "v-test-1"},
    ]
    assert [row["image_id"] for row in build_cache_script.select_rows(rows, "all", "all", 0)] == [
        "f-ref-1", "f-test-1", "v-ref-1", "v-test-1"
    ]
    assert [row["image_id"] for row in build_cache_script.select_rows(rows, "Vistel", "all", 0)] == [
        "v-ref-1", "v-test-1"
    ]
    assert [row["image_id"] for row in build_cache_script.select_rows(rows, "all", "reference", 0)] == [
        "f-ref-1", "v-ref-1"
    ]
    assert [row["image_id"] for row in build_cache_script.select_rows(rows, "all", "all", 2)] == [
        "f-ref-1", "f-test-1"
    ]


def test_main_fire_cache_structure(manifested_layout, build_cache_script, capsys):
    layout = manifested_layout
    code = build_cache_script.main(
        [
            "--dataset-root", str(layout.root),
            "--image-size", "32",
            "--dataset", "FIRE",
            "--source-split", "reference",
            "--limit", "1",
            "--clip-limit", "2.0",
            "--tile-grid", "4",
            "--margin", "4",
        ]
    )
    assert code == 0
    cache_dir = layout.dl_cache_dir(32)
    assert (cache_dir / "params.json").is_file()
    assert len(list((cache_dir / "FIRE").glob("*.npz"))) == 1

    selected = build_cache_script.select_rows(load_manifest(layout), "FIRE", "reference", 1)
    image_id = selected[0]["image_id"]
    npz_path = cache_dir / "FIRE" / f"{image_id}.npz"
    assert npz_path.is_file()

    with np.load(npz_path, allow_pickle=False) as data:
        assert set(data.files) == {"image", "green_clahe", "fov_mask", "meta_json"}
        image = data["image"]
        green = data["green_clahe"]
        mask = data["fov_mask"]
        meta = json.loads(data["meta_json"].item())
    assert image.shape == (32, 32, 3)
    assert image.dtype == np.uint8
    assert green.shape == (32, 32)
    assert green.dtype == np.uint8
    assert mask.shape == (32, 32)
    assert set(np.unique(mask)).issubset({0, 255})
    assert np.all(image[mask == 0] == 0)
    assert np.all(green[mask == 0] == 0)
    assert meta["image_id"] == image_id
    assert meta["dataset"] == "FIRE"
    assert meta["source_split"] == "reference"
    assert meta["has_vessel_map"] is False
    assert meta["vessel_path"] == ""
    assert meta["image_path"] == selected[0]["image_path"]
    assert meta["operation_order"] == build_cache_script.OPERATION_ORDER
    assert meta["output_width"] == meta["output_height"] == 32
    x0, y0, x1, y1 = meta["crop_box"]
    assert meta["scale_x"] == pytest.approx(32 / (x1 - x0))
    assert meta["scale_y"] == pytest.approx(32 / (y1 - y0))

    params = json.loads((cache_dir / "params.json").read_text(encoding="utf-8"))
    assert params == build_cache_script.build_params(32, 4, 2.0, 4)


def test_main_vistel_cache_contains_vessel_mask(manifested_layout, build_cache_script):
    layout = manifested_layout
    code = build_cache_script.main(
        [
            "--dataset-root", str(layout.root),
            "--image-size", "32",
            "--dataset", "Vistel",
            "--source-split", "test",
            "--limit", "1",
            "--tile-grid", "4",
            "--margin", "4",
        ]
    )
    assert code == 0
    selected = build_cache_script.select_rows(load_manifest(layout), "Vistel", "test", 1)
    image_id = selected[0]["image_id"]
    npz_path = layout.dl_cache_dir(32) / "Vistel" / f"{image_id}.npz"
    assert npz_path.is_file()

    with np.load(npz_path, allow_pickle=False) as data:
        assert set(data.files) == {"image", "green_clahe", "fov_mask", "meta_json", "vessel_mask"}
        mask = data["fov_mask"]
        vessel_mask = data["vessel_mask"]
        meta = json.loads(data["meta_json"].item())
    assert set(np.unique(vessel_mask)).issubset({0, 255})
    assert vessel_mask.shape == mask.shape
    assert np.all(vessel_mask[mask == 0] == 0)
    assert vessel_mask.any()
    assert meta["has_vessel_map"] is True
    assert meta["vessel_path"] != ""
    assert "Vistel computed" in meta["mask_source"]


def test_main_is_deterministic(manifested_layout, build_cache_script, capsys):
    layout = manifested_layout
    args = [
        "--dataset-root", str(layout.root),
        "--image-size", "32",
        "--dataset", "FIRE",
        "--source-split", "reference",
        "--limit", "1",
        "--tile-grid", "4",
        "--margin", "4",
    ]
    assert build_cache_script.main(args) == 0
    npz_path = layout.dl_cache_dir(32) / "FIRE" / "A01_1.npz"
    with np.load(npz_path, allow_pickle=False) as data:
        first = {key: data[key].copy() for key in data.files}
    capsys.readouterr()

    assert build_cache_script.main(args) == 0
    with np.load(npz_path, allow_pickle=False) as data:
        second = {key: data[key].copy() for key in data.files}
    assert set(first) == set(second)
    for key in first:
        if first[key].dtype.kind in "US":
            assert first[key].item() == second[key].item()
        else:
            np.testing.assert_array_equal(first[key], second[key])


def test_params_conflict_is_rejected(manifested_layout, build_cache_script, capsys):
    layout = manifested_layout
    base_args = [
        "--dataset-root", str(layout.root),
        "--image-size", "32",
        "--dataset", "FIRE",
        "--source-split", "reference",
        "--limit", "1",
        "--margin", "4",
    ]
    assert build_cache_script.main(base_args) == 0
    npz_path = layout.dl_cache_dir(32) / "FIRE" / "A01_1.npz"
    before = npz_path.read_bytes()
    capsys.readouterr()

    assert build_cache_script.main([*base_args[:-1], "5"]) == 1
    assert "params.json" in capsys.readouterr().out
    assert npz_path.read_bytes() == before


def test_main_requires_image_size(manifested_layout, build_cache_script):
    with pytest.raises(SystemExit) as exc_info:
        build_cache_script.main(["--dataset-root", str(manifested_layout.root)])
    assert exc_info.value.code == 2


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--image-size", "0"],
        ["--image-size", "32", "--clip-limit", "0"],
        ["--image-size", "32", "--tile-grid", "0"],
        ["--image-size", "32", "--margin", "-1"],
        ["--image-size", "32", "--limit", "-1"],
    ],
)
def test_invalid_cli_arguments(manifested_layout, build_cache_script, capsys, extra_args):
    code = build_cache_script.main(["--dataset-root", str(manifested_layout.root), *extra_args])
    output = capsys.readouterr().out
    assert code == 1
    assert "参数非法" in output


def test_missing_dataset_layout_reports_error(tmp_path, build_cache_script, capsys):
    code = build_cache_script.main(
        ["--dataset-root", str(tmp_path / "missing"), "--image-size", "32"]
    )
    output = capsys.readouterr().out
    assert code == 1
    assert "Missing:" in output
