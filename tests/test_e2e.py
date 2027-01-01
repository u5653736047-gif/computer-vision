from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("cv2")

from _support import REPO_ROOT, patch_audit_constants  # noqa: E402
from preprocess.common import audit, manifest  # noqa: E402
from preprocess.common.io_fundus import read_gray  # noqa: E402
from preprocess.common.manifest import load_manifest  # noqa: E402
from preprocess.common.paths import DatasetLayout  # noqa: E402

IMAGE_SIZE = 32
LONG_SIDE = 32
MARGIN = 4
TILE_GRID = 4
KEYPOINT_VARIANT = "green_clahe_long32_clip2_grid4_m4_area"
GLOBAL_CLASHE_VARIANT = "green_clahe_size32_clip2_grid4_m4_area"
GLOBAL_RAW_VARIANT = "green_raw_size32_m4_area"
GLOBAL_ZSCORE_VARIANT = "green_zscore_size32_m4_area"


def _run_chain(layout, keypoint_script, global_script, build_cache_script, compute_stats_script):
    root = str(layout.root)
    assert manifest.main(["--dataset-root", root]) == 0
    assert audit.main(["--dataset-root", root]) == 0
    assert keypoint_script.main(
        [
            "--dataset-root", root,
            "--long-side", str(LONG_SIDE),
            "--margin", str(MARGIN),
            "--tile-grid", str(TILE_GRID),
        ]
    ) == 0
    for mode in ("green_raw", "green_clahe", "green_zscore"):
        assert global_script.main(
            [
                "--dataset-root", root,
                "--mode", mode,
                "--size", str(IMAGE_SIZE),
                "--margin", str(MARGIN),
                "--tile-grid", str(TILE_GRID),
            ]
        ) == 0
    assert build_cache_script.main(
        [
            "--dataset-root", root,
            "--image-size", str(IMAGE_SIZE),
            "--margin", str(MARGIN),
            "--tile-grid", str(TILE_GRID),
        ]
    ) == 0
    assert compute_stats_script.main(
        ["--dataset-root", root, "--image-size", str(IMAGE_SIZE)]
    ) == 0


def _cache_path(layout, row):
    return layout.dl_cache_dir(IMAGE_SIZE) / str(row["dataset"]) / f"{row['image_id']}.npz"


def test_full_preprocessing_chain_runs_end_to_end(
    make_dataset,
    monkeypatch,
    keypoint_script,
    global_script,
    build_cache_script,
    compute_stats_script,
):
    root = make_dataset("眼底测试数据")
    layout = DatasetLayout(root)
    patch_audit_constants(monkeypatch, audit)
    _run_chain(layout, keypoint_script, global_script, build_cache_script, compute_stats_script)

    rows = load_manifest(layout)
    assert len(rows) == 10
    audit_report = json.loads(layout.audit_json_path.read_text(encoding="utf-8"))
    assert audit_report["ok"] is True
    assert audit_report["manifest_rows"] == len(rows)

    keypoint_dir = layout.traditional_variant_dir("keypoint", KEYPOINT_VARIANT)
    global_clahe_dir = layout.traditional_variant_dir("global", GLOBAL_CLASHE_VARIANT)
    global_raw_dir = layout.traditional_variant_dir("global", GLOBAL_RAW_VARIANT)
    global_zscore_dir = layout.traditional_variant_dir("global", GLOBAL_ZSCORE_VARIANT)
    for variant_dir in (keypoint_dir, global_clahe_dir, global_raw_dir, global_zscore_dir):
        assert (variant_dir / "params.json").is_file()

    for row in rows:
        dataset = str(row["dataset"])
        source_split = str(row["source_split"])
        image_id = str(row["image_id"])
        keypoint_base = keypoint_dir / dataset / source_split
        for relative in (
            f"images/{image_id}.png",
            f"green/{image_id}.png",
            f"masks/{image_id}.png",
            f"meta/{image_id}.json",
        ):
            assert (keypoint_base / relative).is_file()

        for variant_dir, extension in (
            (global_raw_dir, ".png"),
            (global_clahe_dir, ".png"),
            (global_zscore_dir, ".npy"),
        ):
            global_base = variant_dir / dataset / source_split
            assert (global_base / "images" / f"{image_id}{extension}").is_file()
            assert (global_base / "masks" / f"{image_id}.png").is_file()
            assert (global_base / "meta" / f"{image_id}.json").is_file()

        cache_path = _cache_path(layout, row)
        assert cache_path.is_file()
        with np.load(cache_path, allow_pickle=False) as data:
            assert {"image", "green_clahe", "fov_mask", "meta_json"}.issubset(data.files)
            if dataset == "Vistel":
                assert "vessel_mask" in data.files

    stats_path = layout.dl_cache_dir(IMAGE_SIZE) / "stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    train_rows = [row for row in rows if row["split"] == "train"]
    assert stats["split"] == "train"
    assert stats["dataset"] == "all"
    assert stats["counts"]["images"] == len(train_rows)
    assert stats["counts"]["images"] < len(rows)

    image_chunks = []
    green_chunks = []
    pixels = 0
    for row in train_rows:
        with np.load(_cache_path(layout, row), allow_pickle=False) as data:
            mask = data["fov_mask"] > 0
            image_chunks.append(data["image"].astype(np.float64)[mask] / 255.0)
            green_chunks.append(data["green_clahe"].astype(np.float64)[mask] / 255.0)
            pixels += int(mask.sum())
    image_pixels = np.concatenate(image_chunks, axis=0)
    green_pixels = np.concatenate(green_chunks)
    assert stats["counts"]["pixels"] == pixels
    np.testing.assert_allclose(stats["image"]["mean"], image_pixels.mean(axis=0), atol=1e-12)
    np.testing.assert_allclose(stats["image"]["std"], image_pixels.std(axis=0), atol=1e-12)
    assert stats["green_clahe"]["mean"] == pytest.approx(float(green_pixels.mean()), abs=1e-12)
    assert stats["green_clahe"]["std"] == pytest.approx(float(green_pixels.std()), abs=1e-12)


def _snapshot(layout):
    rows = load_manifest(layout)
    keypoint_base = (
        layout.traditional_variant_dir("keypoint", KEYPOINT_VARIANT) / "FIRE" / "reference"
    )
    zscore_path = (
        layout.traditional_variant_dir("global", GLOBAL_ZSCORE_VARIANT)
        / "FIRE" / "reference" / "images" / "A01_1.npy"
    )
    caches = {}
    for row in rows:
        with np.load(_cache_path(layout, row), allow_pickle=False) as data:
            caches[(row["dataset"], row["image_id"])] = {
                key: data[key].copy() for key in data.files
            }
    return {
        "manifest": layout.manifest_csv_path.read_bytes(),
        "splits": layout.splits_json_path.read_bytes(),
        "audit": layout.audit_json_path.read_bytes(),
        "stats": (layout.dl_cache_dir(IMAGE_SIZE) / "stats.json").read_bytes(),
        "keypoint": {
            "image": read_gray(keypoint_base / "images" / "A01_1.png"),
            "green": read_gray(keypoint_base / "green" / "A01_1.png"),
            "mask": read_gray(keypoint_base / "masks" / "A01_1.png"),
            "meta": (keypoint_base / "meta" / "A01_1.json").read_text(encoding="utf-8"),
        },
        "zscore": np.load(zscore_path, allow_pickle=False).copy(),
        "caches": caches,
    }


def _assert_snapshots_equal(first, second):
    for key in ("manifest", "splits", "audit", "stats"):
        assert first[key] == second[key]

    for key in ("image", "green", "mask"):
        np.testing.assert_array_equal(first["keypoint"][key], second["keypoint"][key])
    assert first["keypoint"]["meta"] == second["keypoint"]["meta"]
    np.testing.assert_array_equal(first["zscore"], second["zscore"])

    assert set(first["caches"]) == set(second["caches"])
    for sample_key in first["caches"]:
        assert set(first["caches"][sample_key]) == set(second["caches"][sample_key])
        for field in first["caches"][sample_key]:
            left = first["caches"][sample_key][field]
            right = second["caches"][sample_key][field]
            if left.dtype.kind in "US":
                assert left.item() == right.item()
            else:
                np.testing.assert_array_equal(left, right)


def test_chain_rerun_is_deterministic(
    tiny_dataset,
    monkeypatch,
    keypoint_script,
    global_script,
    build_cache_script,
    compute_stats_script,
):
    layout = DatasetLayout(tiny_dataset)
    patch_audit_constants(monkeypatch, audit)
    _run_chain(layout, keypoint_script, global_script, build_cache_script, compute_stats_script)
    first = _snapshot(layout)

    _run_chain(layout, keypoint_script, global_script, build_cache_script, compute_stats_script)
    second = _snapshot(layout)

    _assert_snapshots_equal(first, second)


def test_scripts_run_from_another_working_directory(tiny_dataset, tmp_path):
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    manifest_script = REPO_ROOT / "preprocess" / "common" / "manifest.py"
    manifest_result = subprocess.run(
        [sys.executable, str(manifest_script), "--dataset-root", str(tiny_dataset)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    assert manifest_result.returncode == 0, manifest_result.stdout + manifest_result.stderr

    keypoint_script_path = REPO_ROOT / "preprocess" / "traditional" / "01_prepare_keypoint.py"
    keypoint_result = subprocess.run(
        [
            sys.executable, str(keypoint_script_path),
            "--dataset-root", str(tiny_dataset),
            "--dataset", "FIRE",
            "--source-split", "reference",
            "--limit", "1",
            "--long-side", "32",
            "--tile-grid", "4",
            "--margin", "4",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    assert keypoint_result.returncode == 0, keypoint_result.stdout + keypoint_result.stderr

    layout = DatasetLayout(tiny_dataset)
    assert layout.manifest_csv_path.is_file()
    image_path = (
        layout.traditional_variant_dir("keypoint", KEYPOINT_VARIANT)
        / "FIRE" / "reference" / "images" / "A01_1.png"
    )
    assert image_path.is_file()
