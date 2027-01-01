from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from _support import (
    FIRE_GROUPS,
    FIRE_REFERENCE_IMAGES,
    FIRE_TEST_IMAGES,
    VISTEL_GROUPS,
    VISTEL_REFERENCE_IMAGES,
    VISTEL_TEST_IMAGES,
    fundus_image,
    save_array,
)
from preprocess.common import manifest
from preprocess.common.manifest import MANIFEST_COLUMNS, build_manifest, load_manifest, write_manifest
from preprocess.common.paths import (
    FIRE_MASK_REL,
    ODFOVEA_REL,
    DatasetLayout,
    fire_control_points_rel,
    fire_image_rel,
    vistel_image_rel,
    vistel_vessel_rel,
)


def test_fire_and_vistel_naming_helpers():
    assert manifest._fire_group_id("A01_1", "reference") == "A01"
    assert manifest._fire_group_id("A01_2", "test") == "A01"
    for stem, source_split in (("A01_2", "reference"), ("A01_1", "test"), ("A01", "reference")):
        with pytest.raises(ValueError):
            manifest._fire_group_id(stem, source_split)

    assert manifest._vistel_group_and_index("vistel001_left_1") == ("vistel001_left", 1)
    assert manifest._vistel_group_and_index("vistel002_right_0") == ("vistel002_right", 0)
    for stem in ("vistel001_left", "vistel001_center_1", "foo_1", "vistel001_left_1.jpg"):
        with pytest.raises(ValueError):
            manifest._vistel_group_and_index(stem)


def test_split_groups_is_deterministic_and_group_level():
    groups = [f"g{index}" for index in range(1, 7)]
    train_a, val_a = manifest._split_groups(groups, seed=7, val_ratio=0.3)
    train_b, val_b = manifest._split_groups(list(reversed(groups)), seed=7, val_ratio=0.3)

    assert (train_a, val_a) == (train_b, val_b)
    assert train_a == sorted(train_a)
    assert val_a == sorted(val_a)
    assert set(train_a).isdisjoint(val_a)
    assert set(train_a) | set(val_a) == set(groups)
    assert len(val_a) == 2
    assert len(train_a) == 4

    train_small, val_small = manifest._split_groups(groups, seed=1, val_ratio=0.01)
    assert len(val_small) == 1
    assert len(train_small) == 5

    train_large, val_large = manifest._split_groups(groups, seed=1, val_ratio=0.99)
    assert len(val_large) == 5
    assert len(train_large) == 1

    with pytest.raises(ValueError, match="at least two groups"):
        manifest._split_groups(["only"], seed=1, val_ratio=0.2)
    with pytest.raises(ValueError, match="at least two groups"):
        manifest._split_groups([], seed=1, val_ratio=0.2)


def test_build_manifest_rows_groups_and_paths(tiny_dataset):
    layout = DatasetLayout(tiny_dataset)
    rows, splits = build_manifest(layout, seed=42, val_ratio=0.2)

    assert len(rows) == 10
    assert rows == sorted(rows, key=lambda row: (row["dataset"], row["source_split"], row["image_id"]))
    assert len({(row["dataset"], row["image_id"]) for row in rows}) == 10

    fire_rows = [row for row in rows if row["dataset"] == "FIRE"]
    vistel_rows = [row for row in rows if row["dataset"] == "Vistel"]
    assert len(fire_rows) == 5
    assert len(vistel_rows) == 5
    assert {row["image_id"] for row in fire_rows if row["source_split"] == "reference"} == set(FIRE_REFERENCE_IMAGES)
    assert {row["image_id"] for row in fire_rows if row["source_split"] == "test"} == set(FIRE_TEST_IMAGES)
    assert {row["image_id"] for row in vistel_rows if row["source_split"] == "reference"} == set(VISTEL_REFERENCE_IMAGES)
    assert {row["image_id"] for row in vistel_rows if row["source_split"] == "test"} == set(VISTEL_TEST_IMAGES)

    for row in rows:
        assert row["split"] in {"train", "val", "test"}
        assert row["original_width"] == 64
        assert row["original_height"] == 64
        assert "\\" not in row["image_path"]
        assert not Path(row["image_path"]).is_absolute()
        assert (row["source_split"] == "test") == (row["split"] == "test")

        if row["dataset"] == "FIRE":
            assert row["image_path"] == fire_image_rel(str(row["source_split"]), str(row["image_id"]))
            assert row["vessel_path"] == ""
            assert row["fov_mask_path"] == FIRE_MASK_REL
            assert row["landmarks_path"] == fire_control_points_rel(str(row["group_id"]))
            assert row["group_id"] in FIRE_GROUPS
        else:
            assert row["image_path"] == vistel_image_rel(str(row["source_split"]), str(row["image_id"]))
            assert row["vessel_path"] == vistel_vessel_rel(str(row["source_split"]), str(row["image_id"]))
            assert row["fov_mask_path"] == ""
            assert row["landmarks_path"] == ODFOVEA_REL
            assert row["group_id"] in VISTEL_GROUPS

    for dataset, expected_groups in (("FIRE", FIRE_GROUPS), ("Vistel", VISTEL_GROUPS)):
        dataset_rows = [row for row in rows if row["dataset"] == dataset]
        reference_rows = [row for row in dataset_rows if row["source_split"] == "reference"]
        test_rows = [row for row in dataset_rows if row["source_split"] == "test"]
        train_groups = {row["group_id"] for row in dataset_rows if row["split"] == "train"}
        val_groups = {row["group_id"] for row in dataset_rows if row["split"] == "val"}
        test_groups = {row["group_id"] for row in test_rows}

        assert train_groups.isdisjoint(val_groups)
        assert train_groups | val_groups == {row["group_id"] for row in reference_rows}
        assert test_groups == {row["group_id"] for row in test_rows}
        assert set(expected_groups) >= {row["group_id"] for row in reference_rows}

    for group in VISTEL_GROUPS:
        reference_splits = {
            row["split"]
            for row in vistel_rows
            if row["source_split"] == "reference" and row["group_id"] == group
        }
        assert len(reference_splits) == 1

    assert splits["seed"] == 42
    assert splits["val_ratio"] == 0.2
    assert splits["generated_by"] == "preprocess/common/manifest.py"
    assert set(splits["datasets"]) == {"FIRE", "Vistel"}
    assert splits["datasets"]["FIRE"]["counts"] == {
        "train": 2,
        "val": 1,
        "test": 2,
        "total": 5,
    }
    assert splits["datasets"]["FIRE"]["group_counts"] == {"train": 2, "val": 1, "test": 2}
    assert splits["datasets"]["FIRE"]["source_split_counts"] == {"reference": 3, "test": 2}
    assert splits["datasets"]["Vistel"]["counts"]["total"] == 5
    assert splits["datasets"]["Vistel"]["counts"]["test"] == 2
    assert splits["datasets"]["Vistel"]["group_counts"] == {"train": 1, "val": 1, "test": 2}

    for dataset in ("FIRE", "Vistel"):
        summary = splits["datasets"][dataset]
        dataset_rows = [row for row in rows if row["dataset"] == dataset]
        for split_name in ("train", "val", "test"):
            expected_ids = sorted(row["image_id"] for row in dataset_rows if row["split"] == split_name)
            expected_groups = sorted({row["group_id"] for row in dataset_rows if row["split"] == split_name})
            assert summary["image_ids"][split_name] == expected_ids
            assert summary["groups"][split_name] == expected_groups
            assert summary["counts"][split_name] == len(expected_ids)


def test_build_manifest_is_deterministic(tiny_dataset):
    layout = DatasetLayout(tiny_dataset)
    rows_a, splits_a = build_manifest(layout, seed=11, val_ratio=0.25)
    rows_b, splits_b = build_manifest(layout, seed=11, val_ratio=0.25)
    assert rows_a == rows_b
    assert splits_a == splits_b


@pytest.mark.parametrize("ratio", [0.0, 1.0, -0.1, 1.1, float("nan")])
def test_build_manifest_rejects_invalid_val_ratio(tiny_dataset, ratio):
    layout = DatasetLayout(tiny_dataset)
    with pytest.raises(ValueError, match="val_ratio"):
        build_manifest(layout, val_ratio=ratio)


def test_missing_fire_control_points_raise(tiny_dataset):
    layout = DatasetLayout(tiny_dataset)
    layout.fire_control_points("A01").unlink()
    with pytest.raises(FileNotFoundError, match="missing FIRE control points"):
        build_manifest(layout)


def test_missing_vistel_vessel_map_raises(tiny_dataset):
    layout = DatasetLayout(tiny_dataset)
    layout.vistel_vessel("reference", VISTEL_REFERENCE_IMAGES[0]).unlink()
    with pytest.raises(FileNotFoundError, match="missing Vistel vessel map"):
        build_manifest(layout)


def test_missing_odfovea_entry_raises(tiny_dataset):
    layout = DatasetLayout(tiny_dataset)
    odfovea = json.loads(layout.odfovea_path.read_text(encoding="utf-8"))
    del odfovea[f"{VISTEL_REFERENCE_IMAGES[0]}.jpg"]
    layout.odfovea_path.write_text(json.dumps(odfovea, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(KeyError, match="missing odfovea.json entry"):
        build_manifest(layout)


def test_fire_reference_suffix_rule_is_enforced(tiny_dataset):
    save_array(tiny_dataset / "FIRE" / "reference" / "A09_2.jpg", fundus_image())
    with pytest.raises(ValueError, match="does not end with _1"):
        build_manifest(DatasetLayout(tiny_dataset))


def test_vistel_test_must_be_zero_image(tiny_dataset):
    save_array(tiny_dataset / "Vistel" / "test" / "vistel001_left_1.jpg", fundus_image())
    with pytest.raises(ValueError, match="must be the _0 image"):
        build_manifest(DatasetLayout(tiny_dataset))


def test_vistel_zero_image_cannot_be_reference(tiny_dataset):
    save_array(tiny_dataset / "Vistel" / "reference" / "vistel001_left_0.jpg", fundus_image())
    with pytest.raises(ValueError, match="belongs to test"):
        build_manifest(DatasetLayout(tiny_dataset))


def test_vistel_name_must_match_pattern(tiny_dataset):
    save_array(tiny_dataset / "Vistel" / "reference" / "bad_name.jpg", fundus_image())
    with pytest.raises(ValueError, match="unexpected Vistel image name"):
        build_manifest(DatasetLayout(tiny_dataset))


def test_write_and_load_manifest_roundtrip(tiny_dataset):
    layout = DatasetLayout(tiny_dataset)
    rows, splits = build_manifest(layout)
    write_manifest(layout, rows, splits)

    assert layout.manifest_csv_path.is_file()
    assert layout.splits_json_path.is_file()
    raw_csv = layout.manifest_csv_path.read_bytes()
    assert b"\r\n" not in raw_csv
    header = layout.manifest_csv_path.read_text(encoding="utf-8").splitlines()[0]
    assert header == ",".join(MANIFEST_COLUMNS)

    with layout.manifest_csv_path.open("r", encoding="utf-8", newline="") as handle:
        raw_rows = list(csv.DictReader(handle))
    assert len(raw_rows) == 10
    assert all("\\" not in row["image_path"] for row in raw_rows)
    assert all(not Path(row["image_path"]).is_absolute() for row in raw_rows)

    loaded = load_manifest(layout)
    assert loaded == rows
    assert all(isinstance(row["original_width"], int) for row in loaded)
    assert all(isinstance(row["original_height"], int) for row in loaded)

    splits_text = layout.splits_json_path.read_text(encoding="utf-8")
    assert splits_text.endswith("\n")
    assert json.loads(splits_text) == splits


def test_load_manifest_rejects_bad_header(tiny_dataset):
    layout = DatasetLayout(tiny_dataset)
    layout.ensure_output_dirs()
    layout.manifest_csv_path.write_text("dataset,bad\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected manifest columns"):
        load_manifest(layout)


def test_manifest_cli_writes_files_and_options(tiny_dataset, capsys):
    code = manifest.main(["--dataset-root", str(tiny_dataset), "--seed", "7", "--val-ratio", "0.3"])
    output = capsys.readouterr().out

    assert code == 0
    assert "manifest :" in output
    assert "splits" in output
    assert "FIRE" in output
    assert "Vistel" in output

    layout = DatasetLayout(tiny_dataset)
    rows = load_manifest(layout)
    splits = json.loads(layout.splits_json_path.read_text(encoding="utf-8"))
    assert len(rows) == 10
    assert splits["seed"] == 7
    assert splits["val_ratio"] == 0.3


def test_manifest_cli_rejects_incomplete_layout(tmp_path, capsys):
    code = manifest.main(["--dataset-root", str(tmp_path / "missing")])
    output = capsys.readouterr().out
    assert code == 1
    assert "Missing:" in output
