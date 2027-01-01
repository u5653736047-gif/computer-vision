from __future__ import annotations

import csv

import pytest

from evaluation.data import (
    ClosedSetError,
    available_datasets,
    load_evaluation_split,
    normalize_datasets,
    validate_closed_set,
)
from preprocess.common.manifest import MANIFEST_COLUMNS
from preprocess.common.paths import DatasetLayout


def _rewrite_manifest(layout, mutate):
    with layout.manifest_csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    mutate(rows)
    with layout.manifest_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(MANIFEST_COLUMNS), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def test_load_fire_evaluation_split(manifested_layout):
    layout = manifested_layout
    split = load_evaluation_split(layout, "FIRE")

    assert split.dataset == "FIRE"
    assert [sample.image_id for sample in split.queries] == ["A01_2", "A02_2"]
    assert [sample.image_id for sample in split.references] == ["A01_1", "A02_1", "A03_1"]
    assert split.query_groups == ("A01", "A02")
    assert split.reference_groups == ("A01", "A02", "A03")
    assert all(not hasattr(sample, "group_id") for sample in split.queries)
    assert all(not hasattr(sample, "group_id") for sample in split.references)

    assert all(sample.source_split == "test" and sample.split == "test" for sample in split.queries)
    assert all(sample.source_split == "reference" for sample in split.references)
    assert {sample.split for sample in split.references} == {"train", "val"}

    query = split.queries[0]
    assert query.dataset == "FIRE"
    assert query.image_path == layout.fire_image("test", "A01_2")
    assert query.image_path.is_file()
    assert query.vessel_path is None
    assert query.fov_mask_path == layout.fire_mask_path
    assert query.landmarks_path == layout.fire_control_points("A01")
    assert (query.original_width, query.original_height) == (64, 64)
    assert query.data_root == layout.root


def test_load_vistel_evaluation_split(manifested_layout):
    layout = manifested_layout
    split = load_evaluation_split(layout, "Vistel")

    assert [sample.image_id for sample in split.queries] == [
        "vistel001_left_0",
        "vistel002_right_0",
    ]
    assert [sample.image_id for sample in split.references] == [
        "vistel001_left_1",
        "vistel001_left_2",
        "vistel002_right_1",
    ]
    assert split.query_groups == ("vistel001_left", "vistel002_right")
    assert split.reference_groups == (
        "vistel001_left",
        "vistel001_left",
        "vistel002_right",
    )
    assert {sample.split for sample in split.references} == {"train", "val"}

    reference = split.references[0]
    assert reference.vessel_path is not None
    assert reference.vessel_path.is_file()
    assert reference.fov_mask_path is None
    assert reference.landmarks_path == layout.odfovea_path
    assert reference.image_path.is_file()

    query = split.queries[0]
    assert query.vessel_path is not None
    assert query.vessel_path.parent.name == "test_vessel"


def test_manifest_missing_raises_clear_error(tiny_dataset):
    layout = DatasetLayout(tiny_dataset)
    with pytest.raises(FileNotFoundError, match="manifest not found"):
        load_evaluation_split(layout, "FIRE")


def test_unknown_dataset_and_available_datasets(manifested_layout):
    assert available_datasets(manifested_layout) == ("FIRE", "Vistel")
    with pytest.raises(ValueError, match="not found in manifest"):
        load_evaluation_split(manifested_layout, "Other")
    assert normalize_datasets(None) == ("FIRE", "Vistel")
    assert normalize_datasets(["FIRE", "FIRE", "Vistel"]) == ("FIRE", "Vistel")
    with pytest.raises(ValueError, match="at least one dataset"):
        normalize_datasets([])


def test_closed_set_validation_helpers():
    validate_closed_set(["g1", "g2"], ["g1", "g2", "g3"])
    with pytest.raises(ClosedSetError, match="missing from reference"):
        validate_closed_set(["g1", "g4"], ["g1", "g2"])
    with pytest.raises(ValueError, match="no query"):
        validate_closed_set([], ["g1"])
    with pytest.raises(ValueError, match="no reference"):
        validate_closed_set(["g1"], [])


def test_loader_rejects_test_identity_not_in_gallery(manifested_layout):
    def mutate(rows):
        for row in rows:
            if row["dataset"] == "FIRE" and row["image_id"] == "A01_2":
                row["group_id"] = "UNKNOWN"
                return
        raise AssertionError("target row not found")

    _rewrite_manifest(manifested_layout, mutate)
    with pytest.raises(ClosedSetError, match="FIRE"):
        load_evaluation_split(manifested_layout, "FIRE")
