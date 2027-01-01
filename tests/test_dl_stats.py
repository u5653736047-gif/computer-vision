from __future__ import annotations

import json

import numpy as np
import pytest

from preprocess.common.manifest import load_manifest
from preprocess.common.paths import DatasetLayout

CACHE_SIZE = 8


def _payload(index, split):
    inside = np.zeros((CACHE_SIZE, CACHE_SIZE), dtype=bool)
    inside[:4, :4] = True
    mask = np.zeros((CACHE_SIZE, CACHE_SIZE), dtype=np.uint8)
    mask[inside] = 255
    image = np.zeros((CACHE_SIZE, CACHE_SIZE, 3), dtype=np.uint8)
    green = np.zeros((CACHE_SIZE, CACHE_SIZE), dtype=np.uint8)

    if split == "train":
        yy, xx = np.meshgrid(np.arange(4), np.arange(4), indexing="ij")
        base = 20 + (index * 17) % 130
        for channel in range(3):
            image[:4, :4, channel] = (base + channel * 9 + xx + 2 * yy) % 256
        green[:4, :4] = (base + 50 + 3 * xx + 5 * yy) % 256
    else:
        image[:4, :4] = 255
        green[:4, :4] = 255

    image[~inside] = 250
    green[~inside] = 250
    return {"image": image, "green_clahe": green, "fov_mask": mask}


def _write_cache_set(layout):
    rows = load_manifest(layout)
    payloads = {}
    cache_dir = layout.dl_cache_dir(CACHE_SIZE)
    for index, row in enumerate(rows):
        payload = _payload(index, str(row["split"]))
        key = (str(row["dataset"]), str(row["image_id"]))
        payloads[key] = payload
        path = cache_dir / key[0] / f"{key[1]}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **payload)
    return rows, payloads


def _expected(rows, payloads, dataset):
    selected = [
        row
        for row in rows
        if row["split"] == "train" and (dataset == "all" or row["dataset"] == dataset)
    ]
    image_chunks = []
    green_chunks = []
    pixels = 0
    for row in selected:
        payload = payloads[(str(row["dataset"]), str(row["image_id"]))]
        inside = payload["fov_mask"] > 0
        image_chunks.append(payload["image"].astype(np.float64)[inside] / 255.0)
        green_chunks.append(payload["green_clahe"].astype(np.float64)[inside] / 255.0)
        pixels += int(inside.sum())
    image_pixels = np.concatenate(image_chunks, axis=0)
    green_pixels = np.concatenate(green_chunks)
    return {
        "images": len(selected),
        "pixels": pixels,
        "image_mean": image_pixels.mean(axis=0),
        "image_std": image_pixels.std(axis=0),
        "green_mean": float(green_pixels.mean()),
        "green_std": float(green_pixels.std()),
    }


@pytest.mark.parametrize("dataset", ["all", "FIRE", "Vistel"])
def test_compute_stats_matches_manual_train_only_fov(manifested_layout, compute_stats_script, dataset):
    rows, payloads = _write_cache_set(manifested_layout)
    expected = _expected(rows, payloads, dataset)
    report = compute_stats_script.compute_stats(manifested_layout, CACHE_SIZE, dataset=dataset)

    assert report["split"] == "train"
    assert report["dataset"] == dataset
    assert report["image_size"] == CACHE_SIZE
    assert report["ddof"] == 0
    assert report["counts"] == {"images": expected["images"], "pixels": expected["pixels"]}
    np.testing.assert_allclose(report["image"]["mean"], expected["image_mean"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(report["image"]["std"], expected["image_std"], rtol=0, atol=1e-12)
    assert report["image"]["channel_order"] == "R,G,B"
    assert report["green_clahe"]["mean"] == pytest.approx(expected["green_mean"], abs=1e-12)
    assert report["green_clahe"]["std"] == pytest.approx(expected["green_std"], abs=1e-12)


def test_compute_stats_rejects_bad_image_size(tiny_dataset, compute_stats_script):
    with pytest.raises(ValueError, match="image_size"):
        compute_stats_script.compute_stats(DatasetLayout(tiny_dataset), 0)


def test_compute_stats_rejects_unknown_dataset(manifested_layout, compute_stats_script):
    with pytest.raises(ValueError, match="没有符合条件"):
        compute_stats_script.compute_stats(manifested_layout, CACHE_SIZE, dataset="Other")


def test_compute_stats_requires_cache_directory(manifested_layout, compute_stats_script):
    with pytest.raises(FileNotFoundError, match="缓存目录不存在"):
        compute_stats_script.compute_stats(manifested_layout, CACHE_SIZE)


def test_compute_stats_reports_missing_cache_file(manifested_layout, compute_stats_script):
    rows, _ = _write_cache_set(manifested_layout)
    train_row = next(row for row in rows if row["dataset"] == "FIRE" and row["split"] == "train")
    path = manifested_layout.dl_cache_dir(CACHE_SIZE) / "FIRE" / f"{train_row['image_id']}.npz"
    path.unlink()
    with pytest.raises(FileNotFoundError, match="缺少"):
        compute_stats_script.compute_stats(manifested_layout, CACHE_SIZE, dataset="FIRE")


def test_compute_stats_rejects_missing_cache_keys(manifested_layout, compute_stats_script):
    rows, payloads = _write_cache_set(manifested_layout)
    train_row = next(row for row in rows if row["dataset"] == "FIRE" and row["split"] == "train")
    payload = payloads[("FIRE", str(train_row["image_id"]))]
    path = manifested_layout.dl_cache_dir(CACHE_SIZE) / "FIRE" / f"{train_row['image_id']}.npz"
    np.savez_compressed(path, image=payload["image"], fov_mask=payload["fov_mask"])
    with pytest.raises(ValueError, match="缺少键"):
        compute_stats_script.compute_stats(manifested_layout, CACHE_SIZE, dataset="FIRE")


def test_compute_stats_rejects_bad_cache_arrays(manifested_layout, compute_stats_script):
    cases = [
        ("image_dtype", lambda payload: payload.__setitem__("image", payload["image"].astype(np.float32)), "image 必须是"),
        ("image_shape", lambda payload: payload.__setitem__("image", payload["image"][..., 0]), "image 必须是"),
        ("green_shape", lambda payload: payload.__setitem__("green_clahe", payload["green_clahe"][:7]), "green_clahe 必须是"),
        ("green_dtype", lambda payload: payload.__setitem__("green_clahe", payload["green_clahe"].astype(np.float32)), "green_clahe 必须是"),
        ("mask_shape", lambda payload: payload.__setitem__("fov_mask", payload["fov_mask"][:7]), "fov_mask 形状"),
        ("empty_mask", lambda payload: payload.__setitem__("fov_mask", np.zeros((CACHE_SIZE, CACHE_SIZE), dtype=np.uint8)), "没有前景"),
    ]
    for name, mutate, match in cases:
        rows, payloads = _write_cache_set(manifested_layout)
        train_row = next(row for row in rows if row["dataset"] == "FIRE" and row["split"] == "train")
        payload = {key: value.copy() for key, value in payloads[("FIRE", str(train_row["image_id"]))].items()}
        mutate(payload)
        path = manifested_layout.dl_cache_dir(CACHE_SIZE) / "FIRE" / f"{train_row['image_id']}.npz"
        np.savez_compressed(path, **payload)
        with pytest.raises(ValueError, match=match):
            compute_stats_script.compute_stats(manifested_layout, CACHE_SIZE, dataset="FIRE")


def test_cli_writes_default_and_filtered_stats(manifested_layout, compute_stats_script, capsys):
    _write_cache_set(manifested_layout)
    assert compute_stats_script.main(
        ["--dataset-root", str(manifested_layout.root), "--image-size", str(CACHE_SIZE)]
    ) == 0
    default_path = manifested_layout.dl_cache_dir(CACHE_SIZE) / "stats.json"
    assert default_path.is_file()
    default_report = json.loads(default_path.read_text(encoding="utf-8"))
    assert default_report["dataset"] == "all"
    capsys.readouterr()

    assert compute_stats_script.main(
        ["--dataset-root", str(manifested_layout.root), "--image-size", str(CACHE_SIZE), "--dataset", "FIRE"]
    ) == 0
    filtered_path = manifested_layout.dl_cache_dir(CACHE_SIZE) / "stats_FIRE.json"
    assert filtered_path.is_file()
    assert json.loads(filtered_path.read_text(encoding="utf-8"))["dataset"] == "FIRE"
    assert json.loads(default_path.read_text(encoding="utf-8"))["dataset"] == "all"
    assert "stats_FIRE.json" in capsys.readouterr().out


def test_cli_rejects_bad_image_size(manifested_layout, compute_stats_script, capsys):
    code = compute_stats_script.main(
        ["--dataset-root", str(manifested_layout.root), "--image-size", "0"]
    )
    assert code == 1
    assert "参数非法" in capsys.readouterr().out


def test_cli_reports_missing_cache(manifested_layout, compute_stats_script, capsys):
    code = compute_stats_script.main(
        ["--dataset-root", str(manifested_layout.root), "--image-size", str(CACHE_SIZE)]
    )
    assert code == 1
    assert "缓存目录不存在" in capsys.readouterr().out
    assert not (manifested_layout.dl_cache_dir(CACHE_SIZE) / "stats.json").exists()
