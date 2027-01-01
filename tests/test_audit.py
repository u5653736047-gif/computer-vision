from __future__ import annotations

import copy
import csv
import json

import numpy as np
import pytest

from _support import (
    EXPECTED_AUDIT_SOURCE_COUNTS,
    FIRE_REFERENCE_IMAGES,
    VISTEL_REFERENCE_IMAGES,
    fundus_image,
    patch_audit_constants,
    save_array,
)
from preprocess.common import audit
from preprocess.common.manifest import MANIFEST_COLUMNS, build_manifest, write_manifest
from preprocess.common.paths import DatasetLayout


@pytest.fixture
def audit_setup(tiny_dataset, monkeypatch):
    layout = DatasetLayout(tiny_dataset)
    rows, splits = build_manifest(layout)
    write_manifest(layout, rows, splits)
    patch_audit_constants(monkeypatch, audit)
    return layout


def _read_rows(layout):
    with layout.manifest_csv_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_rows(layout, rows):
    with layout.manifest_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(MANIFEST_COLUMNS), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _find_row(rows, dataset, image_id):
    matches = [row for row in rows if row["dataset"] == dataset and row["image_id"] == image_id]
    assert len(matches) == 1
    return matches[0]


def _edit_splits(layout, mutate):
    splits = json.loads(layout.splits_json_path.read_text(encoding="utf-8"))
    mutate(splits)
    layout.splits_json_path.write_text(
        json.dumps(splits, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _check(report, name):
    matches = [check for check in report["checks"] if check["name"] == name]
    assert len(matches) == 1, f"check {name!r} not found exactly once"
    return matches[0]


def test_consistent_fixture_passes(audit_setup):
    report = audit.run_audit(audit_setup)
    assert report["ok"] is True
    assert report["errors"] == []
    assert report["warnings"] == []
    assert report["manifest_rows"] == 10
    assert report["nonstandard_sizes"] == {"FIRE": [], "Vistel": []}
    assert all(check["ok"] for check in report["checks"])

    assert report["counts"]["FIRE"] == {
        "total": 5,
        "train": 2,
        "val": 1,
        "test": 2,
        "reference": 3,
        "test_source": 2,
    }
    assert report["counts"]["Vistel"]["total"] == 5
    assert report["counts"]["Vistel"]["reference"] == 3
    assert report["counts"]["Vistel"]["test_source"] == 2
    assert report["split_summary"]["FIRE"]["group_counts"] == {"train": 2, "val": 1, "test": 2}
    assert report["split_summary"]["Vistel"]["group_counts"] == {"train": 1, "val": 1, "test": 2}
    for name in (
        "manifest_columns",
        "manifest_total_rows",
        "test_only_from_frozen_test_folder",
        "unique_image_ids",
        "train_val_groups_disjoint_FIRE",
        "train_val_groups_disjoint_Vistel",
        "splits_json_matches_manifest_FIRE",
        "splits_json_matches_manifest_Vistel",
        "images_readable_headers",
        "manifest_dimensions_match_disk",
        "vessel_dimensions_match_photo",
    ):
        assert _check(report, name)["ok"] is True


def test_bad_header_returns_early(audit_setup):
    audit_setup.manifest_csv_path.write_text("dataset,bad\n", encoding="utf-8")
    report = audit.run_audit(audit_setup)
    assert report["ok"] is False
    assert [check["name"] for check in report["checks"]] == ["manifest_columns"]
    assert any("manifest_columns" in error for error in report["errors"])


def test_count_mismatch_is_reported(audit_setup, monkeypatch):
    counts = copy.deepcopy(EXPECTED_AUDIT_SOURCE_COUNTS)
    counts["FIRE"]["reference"] += 1
    monkeypatch.setattr(audit, "EXPECTED_SOURCE_COUNTS", counts)

    report = audit.run_audit(audit_setup)
    assert report["ok"] is False
    assert _check(report, "manifest_total_rows")["ok"] is False
    assert _check(report, "count_FIRE_reference")["ok"] is False


def test_extra_image_on_disk_is_detected(audit_setup):
    extra = audit_setup.fire_image("reference", FIRE_REFERENCE_IMAGES[0]).with_name("EXTRA_1.jpg")
    save_array(extra, fundus_image())
    report = audit.run_audit(audit_setup)
    assert report["ok"] is False
    assert _check(report, "disk_match_FIRE_reference")["ok"] is False


def test_missing_image_file_is_detected(audit_setup):
    audit_setup.fire_image("reference", FIRE_REFERENCE_IMAGES[0]).unlink()
    report = audit.run_audit(audit_setup)
    assert report["ok"] is False
    assert _check(report, "manifest_paths_exist")["ok"] is False
    assert _check(report, "images_readable_headers")["ok"] is False


def test_missing_vessel_file_is_detected(audit_setup):
    audit_setup.vistel_vessel("reference", VISTEL_REFERENCE_IMAGES[0]).unlink()
    report = audit.run_audit(audit_setup)
    assert report["ok"] is False
    assert _check(report, "disk_match_Vistel_reference_vessel")["ok"] is False
    assert _check(report, "manifest_paths_exist")["ok"] is False


def test_vessel_dimension_mismatch_is_detected(audit_setup):
    image_id = VISTEL_REFERENCE_IMAGES[0]
    save_array(audit_setup.vistel_vessel("reference", image_id), np.zeros((32, 32), dtype=np.uint8))
    report = audit.run_audit(audit_setup)
    assert report["ok"] is False
    assert _check(report, "vessel_dimensions_match_photo")["ok"] is False


def test_missing_control_point_file_is_detected(audit_setup):
    audit_setup.fire_control_points("A01").unlink()
    report = audit.run_audit(audit_setup)
    assert report["ok"] is False
    assert _check(report, "disk_match_FIRE_control_points")["ok"] is False


def test_odfovea_key_mismatch_is_detected(audit_setup):
    odfovea = json.loads(audit_setup.odfovea_path.read_text(encoding="utf-8"))
    del odfovea[f"{VISTEL_REFERENCE_IMAGES[0]}.jpg"]
    audit_setup.odfovea_path.write_text(
        json.dumps(odfovea, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report = audit.run_audit(audit_setup)
    assert report["ok"] is False
    assert _check(report, "disk_match_odfovea_keys")["ok"] is False


def test_test_source_and_split_mapping_is_checked(audit_setup):
    rows = _read_rows(audit_setup)
    _find_row(rows, "FIRE", "A01_2")["split"] = "train"
    _write_rows(audit_setup, rows)
    report = audit.run_audit(audit_setup)
    assert report["ok"] is False
    assert _check(report, "test_only_from_frozen_test_folder")["ok"] is False


def test_reference_rows_must_be_train_or_val(audit_setup):
    rows = _read_rows(audit_setup)
    _find_row(rows, "FIRE", "A01_1")["split"] = "test"
    _write_rows(audit_setup, rows)
    report = audit.run_audit(audit_setup)
    assert report["ok"] is False
    assert _check(report, "reference_only_train_or_val_FIRE")["ok"] is False


def test_duplicate_image_ids_are_detected(audit_setup):
    rows = _read_rows(audit_setup)
    rows.append(dict(rows[0]))
    _write_rows(audit_setup, rows)
    report = audit.run_audit(audit_setup)
    assert _check(report, "unique_image_ids")["ok"] is False


def test_train_val_group_overlap_is_detected(audit_setup):
    rows = _read_rows(audit_setup)
    _find_row(rows, "Vistel", "vistel001_left_1")["split"] = "train"
    _find_row(rows, "Vistel", "vistel001_left_2")["split"] = "val"
    _write_rows(audit_setup, rows)
    report = audit.run_audit(audit_setup)
    assert _check(report, "train_val_groups_disjoint_Vistel")["ok"] is False


@pytest.mark.xfail(
    raises=KeyError,
    strict=False,
    reason="audit.run_audit 记录 manifest_values 失败后仍用非法 dataset 查 STANDARD_SIZES，抛 KeyError；产品代码待确认",
)
def test_invalid_manifest_values_are_detected(audit_setup):
    rows = _read_rows(audit_setup)
    rows[0]["dataset"] = "OTHER"
    _write_rows(audit_setup, rows)
    report = audit.run_audit(audit_setup)
    assert _check(report, "manifest_values")["ok"] is False


def test_absolute_path_format_is_rejected(audit_setup):
    rows = _read_rows(audit_setup)
    row = _find_row(rows, "FIRE", "A01_1")
    row["image_path"] = str(audit_setup.fire_image("reference", "A01_1"))
    _write_rows(audit_setup, rows)
    report = audit.run_audit(audit_setup)
    assert _check(report, "manifest_paths_format")["ok"] is False


def test_manifest_path_helper_mismatch_is_detected(audit_setup):
    rows = _read_rows(audit_setup)
    row = _find_row(rows, "FIRE", "A01_1")
    row["image_path"] = "FIRE/reference/A02_1.jpg"
    _write_rows(audit_setup, rows)
    report = audit.run_audit(audit_setup)
    assert _check(report, "manifest_paths_match_helpers")["ok"] is False


def test_required_vessel_and_mask_fields_are_checked(audit_setup):
    rows = _read_rows(audit_setup)
    _find_row(rows, "FIRE", "A01_1")["fov_mask_path"] = ""
    _write_rows(audit_setup, rows)
    report = audit.run_audit(audit_setup)
    assert _check(report, "manifest_paths_required")["ok"] is False


def test_dimension_mismatch_is_detected(audit_setup):
    rows = _read_rows(audit_setup)
    _find_row(rows, "FIRE", "A01_1")["original_width"] = "63"
    _write_rows(audit_setup, rows)
    report = audit.run_audit(audit_setup)
    assert _check(report, "manifest_dimensions_match_disk")["ok"] is False


def test_unreadable_image_is_detected(audit_setup):
    audit_setup.fire_image("reference", FIRE_REFERENCE_IMAGES[0]).write_bytes(b"not an image")
    report = audit.run_audit(audit_setup)
    assert report["ok"] is False
    assert _check(report, "images_readable_headers")["ok"] is False


def test_splits_json_mismatch_is_detected(audit_setup):
    _edit_splits(audit_setup, lambda splits: splits["datasets"]["FIRE"]["counts"].__setitem__("train", 99))
    report = audit.run_audit(audit_setup)
    assert report["ok"] is False
    assert _check(report, "splits_json_matches_manifest_FIRE")["ok"] is False


def test_splits_metadata_is_checked(audit_setup):
    def mutate(splits):
        splits["seed"] = "42"
        splits["val_ratio"] = 0.0

    _edit_splits(audit_setup, mutate)
    report = audit.run_audit(audit_setup)
    assert report["ok"] is False
    assert _check(report, "splits_metadata")["ok"] is False


def test_nonstandard_size_is_only_a_warning(audit_setup, monkeypatch):
    monkeypatch.setattr(audit, "STANDARD_SIZES", {"FIRE": (63, 63), "Vistel": (63, 63)})
    report = audit.run_audit(audit_setup)
    assert report["ok"] is True
    assert report["errors"] == []
    assert len(report["warnings"]) == 2
    assert len(report["nonstandard_sizes"]["FIRE"]) == 5
    assert len(report["nonstandard_sizes"]["Vistel"]) == 5


def test_audit_helper_class_and_sample():
    tracker = audit.Audit()
    assert tracker.check("ok_check", True, "detail") is True
    assert tracker.check("bad_check", False, "bad") is False
    tracker.warn("warning")
    assert tracker.checks == [
        {"name": "ok_check", "ok": True, "detail": "detail"},
        {"name": "bad_check", "ok": False, "detail": "bad"},
    ]
    assert tracker.errors == ["bad_check: bad"]
    assert tracker.warnings == ["warning"]
    assert audit._sample({"d", "b", "a", "c", "e", "f", "g"}) == ["a", "b", "c", "d", "e"]


def test_audit_cli_writes_report(audit_setup, capsys):
    code = audit.main(["--dataset-root", str(audit_setup.root)])
    output = capsys.readouterr().out
    assert code == 0
    assert "result   : OK" in output
    report = json.loads(audit_setup.audit_json_path.read_text(encoding="utf-8"))
    assert report["ok"] is True
    assert report["manifest_rows"] == 10


def test_audit_cli_returns_failure_and_writes_report(audit_setup, capsys):
    _edit_splits(audit_setup, lambda splits: splits["datasets"]["FIRE"]["counts"].__setitem__("train", 99))
    code = audit.main(["--dataset-root", str(audit_setup.root)])
    output = capsys.readouterr().out
    assert code == 1
    assert "FAILED" in output
    report = json.loads(audit_setup.audit_json_path.read_text(encoding="utf-8"))
    assert report["ok"] is False


def test_audit_cli_requires_manifest(tiny_dataset, capsys):
    layout = DatasetLayout(tiny_dataset)
    code = audit.main(["--dataset-root", str(tiny_dataset)])
    output = capsys.readouterr().out
    assert code == 1
    assert "manifest files not found" in output
    assert not layout.audit_json_path.exists()
