"""在 dataset/processed/manifests 下生成冻结清单与训练/验证划分。

清单行写入 manifest.csv（路径相对 DATASET_ROOT，使用 POSIX 风格），
划分溯源信息（seed、val_ratio、图像/组 id）写入 splits.json。
测试集只来自现有的 */test 目录，永不参与训练/验证选择；训练/验证从
reference 中按 group_id 整组切分，确保同一只眼（Vistel）或同一图像对（FIRE）
不会同时出现在两边。
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from preprocess.common.io_fundus import image_size
from preprocess.common.paths import (
    DatasetLayout,
    DatasetLayoutError,
    FIRE_MASK_REL,
    ODFOVEA_REL,
    fire_control_points_rel,
    fire_image_rel,
    vistel_image_rel,
    vistel_vessel_rel,
)

DEFAULT_SEED = 42
DEFAULT_VAL_RATIO = 0.2

MANIFEST_COLUMNS = (
    "dataset",
    "source_split",
    "split",
    "image_id",
    "group_id",
    "image_path",
    "vessel_path",
    "fov_mask_path",
    "landmarks_path",
    "original_width",
    "original_height",
)

VISTEL_ID_PATTERN = re.compile(r"^(vistel\d+_(?:left|right))_(\d+)$")
FIRE_SUFFIX_BY_SOURCE = {"reference": "1", "test": "2"}


def _fire_group_id(stem: str, source_split: str) -> str:
    prefix, _, suffix = stem.rpartition("_")
    if not prefix or suffix != FIRE_SUFFIX_BY_SOURCE[source_split]:
        raise ValueError(
            f"FIRE image {stem!r} in {source_split} does not end with "
            f"_{FIRE_SUFFIX_BY_SOURCE[source_split]}"
        )
    return prefix


def _vistel_group_and_index(stem: str) -> tuple[str, int]:
    match = VISTEL_ID_PATTERN.match(stem)
    if match is None:
        raise ValueError(f"unexpected Vistel image name: {stem!r}")
    return match.group(1), int(match.group(2))


def _split_groups(group_ids: list[str], seed: int, val_ratio: float) -> tuple[list[str], list[str]]:
    """确定性的按组训练/验证划分（输出的组列表已排序）。"""
    groups = sorted(set(group_ids))
    if len(groups) < 2:
        raise ValueError("need at least two groups to build a train/val split")
    shuffled = list(groups)
    random.Random(seed).shuffle(shuffled)
    n_val = max(1, min(len(groups) - 1, int(round(len(groups) * val_ratio))))
    return sorted(shuffled[n_val:]), sorted(shuffled[:n_val])


def _jpg_files(directory: Path) -> list[Path]:
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ".jpg")


def _collect_fire(layout: DatasetLayout, seed: int, val_ratio: float) -> tuple[list[dict[str, object]], dict[str, object]]:
    images: dict[str, dict[str, dict[str, object]]] = {"reference": {}, "test": {}}
    groups_by_source: dict[str, set[str]] = {"reference": set(), "test": set()}

    for source_split in ("reference", "test"):
        for path in _jpg_files(layout.root / "FIRE" / source_split):
            stem = path.stem
            pair_id = _fire_group_id(stem, source_split)
            control_points = layout.fire_control_points(pair_id)
            if not control_points.is_file():
                raise FileNotFoundError(f"missing FIRE control points for pair {pair_id}: {control_points}")
            width, height = image_size(path)
            groups_by_source[source_split].add(pair_id)
            images[source_split][stem] = {
                "dataset": "FIRE",
                "source_split": source_split,
                "image_id": stem,
                "group_id": pair_id,
                "image_path": fire_image_rel(source_split, stem),
                "vessel_path": "",
                "fov_mask_path": FIRE_MASK_REL,
                "landmarks_path": fire_control_points_rel(pair_id),
                "original_width": width,
                "original_height": height,
            }

    train_groups, val_groups = _split_groups(sorted(groups_by_source["reference"]), seed, val_ratio)
    split_of_group = {**{g: "train" for g in train_groups}, **{g: "val" for g in val_groups}}

    rows: list[dict[str, object]] = []
    for source_split in ("reference", "test"):
        for stem, row in images[source_split].items():
            if source_split == "test":
                row["split"] = "test"
            else:
                row["split"] = split_of_group[row["group_id"]]
            rows.append(row)

    meta = {
        "train_groups": train_groups,
        "val_groups": val_groups,
        "test_groups": sorted(groups_by_source["test"]),
        "groups_by_source": {k: sorted(v) for k, v in groups_by_source.items()},
    }
    return rows, meta


def _collect_vistel(layout: DatasetLayout, seed: int, val_ratio: float) -> tuple[list[dict[str, object]], dict[str, object]]:
    odfovea = json.loads(layout.odfovea_path.read_text(encoding="utf-8"))
    images: dict[str, dict[str, dict[str, object]]] = {"reference": {}, "test": {}}
    groups_by_source: dict[str, set[str]] = {"reference": set(), "test": set()}

    for source_split in ("reference", "test"):
        for path in _jpg_files(layout.root / "Vistel" / source_split):
            stem = path.stem
            group_id, index = _vistel_group_and_index(stem)
            if source_split == "test" and index != 0:
                raise ValueError(f"Vistel test image must be the _0 image, got {stem!r}")
            if source_split == "reference" and index == 0:
                raise ValueError(f"Vistel _0 image belongs to test, found in reference: {stem!r}")
            vessel_path = layout.vistel_vessel(source_split, stem)
            if not vessel_path.is_file():
                raise FileNotFoundError(f"missing Vistel vessel map for {stem}: {vessel_path}")
            if f"{stem}.jpg" not in odfovea:
                raise KeyError(f"missing odfovea.json entry for {stem}.jpg")
            width, height = image_size(path)
            groups_by_source[source_split].add(group_id)
            images[source_split][stem] = {
                "dataset": "Vistel",
                "source_split": source_split,
                "image_id": stem,
                "group_id": group_id,
                "image_path": vistel_image_rel(source_split, stem),
                "vessel_path": vistel_vessel_rel(source_split, stem),
                "fov_mask_path": "",
                "landmarks_path": ODFOVEA_REL,
                "original_width": width,
                "original_height": height,
            }

    train_groups, val_groups = _split_groups(sorted(groups_by_source["reference"]), seed, val_ratio)
    split_of_group = {**{g: "train" for g in train_groups}, **{g: "val" for g in val_groups}}

    rows: list[dict[str, object]] = []
    for source_split in ("reference", "test"):
        for stem, row in images[source_split].items():
            if source_split == "test":
                row["split"] = "test"
            else:
                row["split"] = split_of_group[row["group_id"]]
            rows.append(row)

    meta = {
        "train_groups": train_groups,
        "val_groups": val_groups,
        "test_groups": sorted(groups_by_source["test"]),
        "groups_by_source": {k: sorted(v) for k, v in groups_by_source.items()},
    }
    return rows, meta


def _dataset_summary(rows: list[dict[str, object]], meta: dict[str, object]) -> dict[str, object]:
    counts = {"train": 0, "val": 0, "test": 0}
    source_counts = {"reference": 0, "test": 0}
    image_ids: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for row in rows:
        counts[row["split"]] += 1
        source_counts[row["source_split"]] += 1
        image_ids[row["split"]].append(row["image_id"])
    return {
        "counts": {**counts, "total": len(rows)},
        "source_split_counts": source_counts,
        "group_counts": {
            "train": len(meta["train_groups"]),
            "val": len(meta["val_groups"]),
            "test": len(meta["test_groups"]),
        },
        "groups": {
            "train": meta["train_groups"],
            "val": meta["val_groups"],
            "test": meta["test_groups"],
        },
        "image_ids": {key: sorted(value) for key, value in image_ids.items()},
    }


def build_manifest(layout: DatasetLayout, seed: int = DEFAULT_SEED, val_ratio: float = DEFAULT_VAL_RATIO) -> tuple[list[dict[str, object]], dict[str, object]]:
    """收集两个数据集的清单行与划分溯源信息。"""
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be between 0 and 1, got {val_ratio}")

    fire_rows, fire_meta = _collect_fire(layout, seed, val_ratio)
    vistel_rows, vistel_meta = _collect_vistel(layout, seed, val_ratio)
    rows = sorted(fire_rows + vistel_rows, key=lambda row: (row["dataset"], row["source_split"], row["image_id"]))

    splits = {
        "seed": int(seed),
        "val_ratio": float(val_ratio),
        "generated_by": "preprocess/common/manifest.py",
        "datasets": {
            "FIRE": _dataset_summary(fire_rows, fire_meta),
            "Vistel": _dataset_summary(vistel_rows, vistel_meta),
        },
    }
    return rows, splits


def write_manifest(layout: DatasetLayout, rows: list[dict[str, object]], splits: dict[str, object]) -> None:
    layout.ensure_output_dirs()
    with layout.manifest_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(MANIFEST_COLUMNS), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    splits_text = json.dumps(splits, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    layout.splits_json_path.write_text(splits_text, encoding="utf-8")


def load_manifest(layout: DatasetLayout) -> list[dict[str, object]]:
    """读回 manifest.csv，并把宽高转成整数供下游步骤使用。"""
    with layout.manifest_csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != MANIFEST_COLUMNS:
            raise ValueError(
                f"unexpected manifest columns in {layout.manifest_csv_path}: {reader.fieldnames}"
            )
        rows: list[dict[str, object]] = []
        for raw in reader:
            row: dict[str, object] = dict(raw)
            row["original_width"] = int(raw["original_width"])
            row["original_height"] = int(raw["original_height"])
            rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build manifest.csv and splits.json for the fundus datasets.")
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--val-ratio", type=float, default=DEFAULT_VAL_RATIO)
    args = parser.parse_args(argv)

    layout = DatasetLayout.from_env(args.dataset_root)
    try:
        layout.validate()
    except DatasetLayoutError as exc:
        print(exc)
        return 1
    rows, splits = build_manifest(layout, seed=args.seed, val_ratio=args.val_ratio)
    write_manifest(layout, rows, splits)

    print(f"manifest : {layout.manifest_csv_path} ({len(rows)} rows)")
    print(f"splits   : {layout.splits_json_path}")
    for name in ("FIRE", "Vistel"):
        summary = splits["datasets"][name]
        counts = summary["counts"]
        group_counts = summary["group_counts"]
        print(
            f"  {name:<6} train={counts['train']} val={counts['val']} test={counts['test']} "
            f"| groups train={group_counts['train']} val={group_counts['val']} test={group_counts['test']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
