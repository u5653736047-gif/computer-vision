"""核对 dataset/processed/manifests 下的清单与磁盘上的数据集是否一致。

检查数量、文件配对、路径可解析性、划分完整性（训练/验证组不相交、
测试集冻结）以及图像尺寸。报告写入
dataset/processed/manifests/audit.json；发现任何错误时以非零状态退出。
非标准图像尺寸只报告为警告，不算错误。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from preprocess.common.io_fundus import ImageIOError, image_size
from preprocess.common.manifest import MANIFEST_COLUMNS, load_manifest
from preprocess.common.paths import (
    DatasetLayout,
    FIRE_CONTROL_POINTS_DIR_REL,
    FIRE_MASK_REL,
    ODFOVEA_REL,
    fire_control_points_rel,
    fire_image_rel,
    vistel_image_rel,
    vistel_vessel_rel,
)

EXPECTED_SOURCE_COUNTS = {
    "FIRE": {"reference": 134, "test": 134},
    "Vistel": {"reference": 158, "test": 40},
}
EXPECTED_CONTROL_POINTS = 134
EXPECTED_ODFOVEA_KEYS = 198
STANDARD_SIZES = {"FIRE": (2912, 2912), "Vistel": (1812, 1812)}
PATH_COLUMNS = ("image_path", "vessel_path", "fov_mask_path", "landmarks_path")


class Audit:
    def __init__(self) -> None:
        self.checks: list[dict[str, object]] = []
        self.errors: list[str] = []
        self.warnings: list[str] = []

    def check(self, name: str, ok: bool, detail: object) -> bool:
        passed = bool(ok)
        self.checks.append({"name": name, "ok": passed, "detail": detail})
        if not passed:
            self.errors.append(f"{name}: {detail}")
        return passed

    def warn(self, message: str) -> None:
        self.warnings.append(message)


def _jpg_stems(directory: Path) -> set[str]:
    if not directory.is_dir():
        return set()
    return {p.stem for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ".jpg"}


def _png_stems(directory: Path) -> set[str]:
    if not directory.is_dir():
        return set()
    return {p.stem for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ".png"}


def _sample(items: set[str] | list[str], limit: int = 5) -> list[str]:
    return sorted(items)[:limit]


def _read_header(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return next(csv.reader(handle), [])


def run_audit(layout: DatasetLayout) -> dict[str, object]:
    audit = Audit()
    header = _read_header(layout.manifest_csv_path)
    header_ok = audit.check(
        "manifest_columns", tuple(header) == MANIFEST_COLUMNS, list(header)
    )
    if not header_ok:
        return {"ok": False, "errors": audit.errors, "warnings": audit.warnings, "checks": audit.checks}

    rows = load_manifest(layout)
    splits = json.loads(layout.splits_json_path.read_text(encoding="utf-8"))

    # ---- 数量核对 ----------------------------------------------------------
    total_expected = sum(sum(v.values()) for v in EXPECTED_SOURCE_COUNTS.values())
    audit.check("manifest_total_rows", len(rows) == total_expected, f"expected {total_expected}, got {len(rows)}")
    for dataset, expected in EXPECTED_SOURCE_COUNTS.items():
        actual_total = sum(1 for r in rows if r["dataset"] == dataset)
        audit.check(
            f"count_{dataset}_total",
            actual_total == sum(expected.values()),
            f"expected {sum(expected.values())}, got {actual_total}",
        )
        for source_split, expected_count in expected.items():
            actual = sum(
                1 for r in rows if r["dataset"] == dataset and r["source_split"] == source_split
            )
            audit.check(
                f"count_{dataset}_{source_split}",
                actual == expected_count,
                f"expected {expected_count}, got {actual}",
            )

    # ---- 取值与划分完整性 --------------------------------------------------
    bad_values = [
        f"{r['dataset']}/{r['image_id']}"
        for r in rows
        if r["dataset"] not in EXPECTED_SOURCE_COUNTS
        or r["source_split"] not in ("reference", "test")
        or r["split"] not in ("train", "val", "test")
    ]
    audit.check("manifest_values", not bad_values, _sample(bad_values))

    bad_mapping = [
        r["image_id"]
        for r in rows
        if (r["source_split"] == "test") != (r["split"] == "test")
    ]
    audit.check(
        "test_only_from_frozen_test_folder",
        not bad_mapping,
        _sample(bad_mapping),
    )

    id_counts = Counter((r["dataset"], r["image_id"]) for r in rows)
    duplicate_ids = [f"{d}/{i}" for (d, i), n in id_counts.items() if n > 1]
    audit.check("unique_image_ids", not duplicate_ids, _sample(duplicate_ids))

    for dataset in EXPECTED_SOURCE_COUNTS:
        dataset_rows = [r for r in rows if r["dataset"] == dataset]
        groups = {"train": set(), "val": set(), "test": set()}
        for row in dataset_rows:
            groups[row["split"]].add(row["group_id"])
        overlap = sorted(groups["train"] & groups["val"])
        audit.check(
            f"train_val_groups_disjoint_{dataset}",
            not overlap,
            f"overlap={overlap}",
        )
        reference_rows = [r for r in dataset_rows if r["source_split"] == "reference"]
        leaked = [r["image_id"] for r in reference_rows if r["split"] not in ("train", "val")]
        audit.check(
            f"reference_only_train_or_val_{dataset}",
            not leaked,
            _sample(leaked),
        )

    # ---- splits.json 一致性 ------------------------------------------------
    seed_ok = isinstance(splits.get("seed"), int)
    ratio = splits.get("val_ratio")
    ratio_ok = isinstance(ratio, (int, float)) and 0.0 < float(ratio) < 1.0
    audit.check("splits_metadata", seed_ok and ratio_ok, {"seed": splits.get("seed"), "val_ratio": ratio})

    split_summary: dict[str, object] = {}
    for dataset in EXPECTED_SOURCE_COUNTS:
        dataset_rows = [r for r in rows if r["dataset"] == dataset]
        summary = splits.get("datasets", {}).get(dataset, {})
        problems: list[str] = []
        for split_name in ("train", "val", "test"):
            manifest_ids = sorted(r["image_id"] for r in dataset_rows if r["split"] == split_name)
            manifest_groups = sorted({r["group_id"] for r in dataset_rows if r["split"] == split_name})
            if summary.get("image_ids", {}).get(split_name) != manifest_ids:
                problems.append(f"image_ids[{split_name}] mismatch")
            if summary.get("groups", {}).get(split_name) != manifest_groups:
                problems.append(f"groups[{split_name}] mismatch")
            if summary.get("counts", {}).get(split_name) != len(manifest_ids):
                problems.append(f"counts[{split_name}] mismatch")
        for source_split in ("reference", "test"):
            expected_count = sum(1 for r in dataset_rows if r["source_split"] == source_split)
            if summary.get("source_split_counts", {}).get(source_split) != expected_count:
                problems.append(f"source_split_counts[{source_split}] mismatch")
        audit.check(f"splits_json_matches_manifest_{dataset}", not problems, problems)
        split_summary[dataset] = {
            "counts": summary.get("counts"),
            "group_counts": summary.get("group_counts"),
        }

    # ---- 磁盘文件与 manifest 对照 -----------------------------------------
    for dataset in EXPECTED_SOURCE_COUNTS:
        for source_split in ("reference", "test"):
            manifest_ids = {
                r["image_id"] for r in rows if r["dataset"] == dataset and r["source_split"] == source_split
            }
            disk_ids = _jpg_stems(layout.root / dataset / source_split)
            missing_on_disk = manifest_ids - disk_ids
            missing_in_manifest = disk_ids - manifest_ids
            audit.check(
                f"disk_match_{dataset}_{source_split}",
                not missing_on_disk and not missing_in_manifest,
                {
                    "missing_on_disk": _sample(missing_on_disk),
                    "missing_in_manifest": _sample(missing_in_manifest),
                },
            )

    for source_split in ("reference", "test"):
        manifest_ids = {
            r["image_id"] for r in rows if r["dataset"] == "Vistel" and r["source_split"] == source_split
        }
        vessel_ids = _png_stems(layout.root / "Vistel" / f"{source_split}_vessel")
        audit.check(
            f"disk_match_Vistel_{source_split}_vessel",
            manifest_ids == vessel_ids,
            {
                "missing_on_disk": _sample(manifest_ids - vessel_ids),
                "missing_in_manifest": _sample(vessel_ids - manifest_ids),
            },
        )

    fire_pairs = sorted({r["group_id"] for r in rows if r["dataset"] == "FIRE"})
    control_dir = layout.root / FIRE_CONTROL_POINTS_DIR_REL
    disk_control = {p.name for p in control_dir.glob("control_points_*_1_2.txt")} if control_dir.is_dir() else set()
    manifest_control = {Path(fire_control_points_rel(pair)).name for pair in fire_pairs}
    audit.check(
        "disk_match_FIRE_control_points",
        len(manifest_control) == EXPECTED_CONTROL_POINTS and manifest_control == disk_control,
        {
            "expected": EXPECTED_CONTROL_POINTS,
            "disk": len(disk_control),
            "missing_on_disk": _sample(manifest_control - disk_control),
            "missing_in_manifest": _sample(disk_control - manifest_control),
        },
    )

    odfovea = json.loads(layout.odfovea_path.read_text(encoding="utf-8"))
    vistel_expected_keys = {
        f"{r['image_id']}.jpg" for r in rows if r["dataset"] == "Vistel"
    }
    odfovea_keys = set(odfovea.keys())
    audit.check(
        "disk_match_odfovea_keys",
        len(odfovea_keys) == EXPECTED_ODFOVEA_KEYS and odfovea_keys == vistel_expected_keys,
        {
            "expected": EXPECTED_ODFOVEA_KEYS,
            "actual": len(odfovea_keys),
            "missing": _sample(vistel_expected_keys - odfovea_keys),
            "extra": _sample(odfovea_keys - vistel_expected_keys),
        },
    )

    # ---- 路径 -------------------------------------------------------------
    bad_format: list[str] = []
    missing_paths: list[str] = []
    wrong_required: list[str] = []
    helper_mismatch: list[str] = []
    for row in rows:
        for column in PATH_COLUMNS:
            value = str(row[column])
            if not value:
                continue
            if "\\" in value or value.startswith("/") or Path(value).is_absolute():
                bad_format.append(f"{row['image_id']}:{column}={value}")
            if not (layout.root / value).is_file():
                missing_paths.append(f"{row['image_id']}:{column}={value}")
        if row["dataset"] == "FIRE":
            if not row["fov_mask_path"] or row["vessel_path"]:
                wrong_required.append(str(row["image_id"]))
            expected_image = fire_image_rel(str(row["source_split"]), str(row["image_id"]))
            expected_mask = FIRE_MASK_REL
            expected_landmarks = fire_control_points_rel(str(row["group_id"]))
            expected_vessel = ""
        else:
            if not row["vessel_path"] or row["fov_mask_path"]:
                wrong_required.append(str(row["image_id"]))
            expected_image = vistel_image_rel(str(row["source_split"]), str(row["image_id"]))
            expected_mask = ""
            expected_landmarks = ODFOVEA_REL
            expected_vessel = vistel_vessel_rel(str(row["source_split"]), str(row["image_id"]))
        actual_tuple = (
            row["image_path"],
            row["vessel_path"],
            row["fov_mask_path"],
            row["landmarks_path"],
        )
        expected_tuple = (expected_image, expected_vessel, expected_mask, expected_landmarks)
        if actual_tuple != expected_tuple:
            helper_mismatch.append(str(row["image_id"]))

    audit.check("manifest_paths_format", not bad_format, _sample(bad_format))
    audit.check("manifest_paths_exist", not missing_paths, _sample(missing_paths))
    audit.check("manifest_paths_required", not wrong_required, _sample(wrong_required))
    audit.check("manifest_paths_match_helpers", not helper_mismatch, _sample(helper_mismatch))

    # ---- 尺寸 -------------------------------------------------------------
    dim_mismatch: list[str] = []
    vessel_mismatch: list[str] = []
    unreadable: list[str] = []
    nonstandard: dict[str, list[dict[str, object]]] = {"FIRE": [], "Vistel": []}
    for row in rows:
        image_path = layout.abs(str(row["image_path"]))
        try:
            width, height = image_size(image_path)
        except ImageIOError as exc:
            unreadable.append(f"{row['image_id']}: {exc}")
            continue
        if (width, height) != (int(row["original_width"]), int(row["original_height"])):
            dim_mismatch.append(f"{row['image_id']}: manifest {row['original_width']}x{row['original_height']} vs disk {width}x{height}")
        if (width, height) != STANDARD_SIZES[str(row["dataset"])]:
            nonstandard[str(row["dataset"])].append(
                {
                    "source_split": row["source_split"],
                    "image_id": row["image_id"],
                    "width": width,
                    "height": height,
                }
            )
        if row["vessel_path"]:
            try:
                vessel_size = image_size(layout.abs(str(row["vessel_path"])))
            except ImageIOError as exc:
                unreadable.append(f"{row['image_id']} vessel: {exc}")
            else:
                if vessel_size != (width, height):
                    vessel_mismatch.append(f"{row['image_id']}: photo {width}x{height} vs vessel {vessel_size[0]}x{vessel_size[1]}")

    audit.check("images_readable_headers", not unreadable, _sample(unreadable))
    audit.check("manifest_dimensions_match_disk", not dim_mismatch, _sample(dim_mismatch))
    audit.check("vessel_dimensions_match_photo", not vessel_mismatch, _sample(vessel_mismatch))

    for dataset, items in nonstandard.items():
        items.sort(key=lambda item: (str(item["source_split"]), str(item["image_id"])))
        if items:
            splits_desc = Counter(str(item["source_split"]) for item in items)
            detail = ", ".join(f"{k}={v}" for k, v in sorted(splits_desc.items()))
            audit.warn(
                f"{dataset}: {len(items)} images differ from standard {STANDARD_SIZES[dataset][0]}x{STANDARD_SIZES[dataset][1]} ({detail}); see nonstandard_sizes"
            )

    counts_report: dict[str, object] = {}
    for dataset in EXPECTED_SOURCE_COUNTS:
        dataset_rows = [r for r in rows if r["dataset"] == dataset]
        counts_report[dataset] = {
            "total": len(dataset_rows),
            "train": sum(1 for r in dataset_rows if r["split"] == "train"),
            "val": sum(1 for r in dataset_rows if r["split"] == "val"),
            "test": sum(1 for r in dataset_rows if r["split"] == "test"),
            "reference": sum(1 for r in dataset_rows if r["source_split"] == "reference"),
            "test_source": sum(1 for r in dataset_rows if r["source_split"] == "test"),
        }

    return {
        "ok": not audit.errors,
        "manifest_rows": len(rows),
        "counts": counts_report,
        "split_summary": split_summary,
        "nonstandard_sizes": nonstandard,
        "warnings": audit.warnings,
        "errors": audit.errors,
        "checks": audit.checks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit manifest.csv and splits.json against the dataset.")
    parser.add_argument("--dataset-root", default=None)
    args = parser.parse_args(argv)

    layout = DatasetLayout.from_env(args.dataset_root)
    if not layout.manifest_csv_path.is_file() or not layout.splits_json_path.is_file():
        print(f"manifest files not found under {layout.manifests_dir}; run preprocess/common/manifest.py first")
        return 1

    report = run_audit(layout)
    layout.manifests_dir.mkdir(parents=True, exist_ok=True)
    layout.audit_json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    failed = [c["name"] for c in report.get("checks", []) if not c["ok"]]
    print(f"audit    : {layout.audit_json_path}")
    print(f"checks   : {sum(1 for c in report.get('checks', []) if c['ok'])}/{len(report.get('checks', []))} passed")
    for warning in report.get("warnings", []):
        print(f"warning  : {warning}")
    for error in report.get("errors", []):
        print(f"error    : {error}")
    print(f"result   : {'OK' if report['ok'] else 'FAILED ' + str(failed)}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
