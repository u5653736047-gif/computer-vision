from __future__ import annotations

import shutil

import numpy as np
import pytest
from PIL import Image

from evaluation import cli
from evaluation.data import ClosedSetError, load_evaluation_split
from _support import FIRE_REFERENCE_IMAGES, FIRE_TEST_IMAGES, VISTEL_REFERENCE_IMAGES, VISTEL_TEST_IMAGES


def _make_distinct(path, seed):
    """改写像素并重新保存 JPEG，保证不同图片文件字节不同。"""
    array = np.asarray(Image.open(path).convert("RGB")).copy()
    height, width = array.shape[:2]
    array[0, 0] = ((seed * 37) % 256, (seed * 73) % 256, (seed * 11) % 256)
    array[height - 1, width - 1] = ((seed * 19) % 256, (seed * 53) % 256, (seed * 97) % 256)
    Image.fromarray(array).save(path, quality=95)


def _make_fire_distinct(layout):
    for index, name in enumerate(FIRE_REFERENCE_IMAGES):
        _make_distinct(layout.root / "FIRE" / "reference" / f"{name}.jpg", index + 1)
    for index, name in enumerate(FIRE_TEST_IMAGES):
        _make_distinct(layout.root / "FIRE" / "test" / f"{name}.jpg", index + 11)


def _make_vistel_distinct(layout):
    for index, name in enumerate(VISTEL_REFERENCE_IMAGES):
        _make_distinct(layout.root / "Vistel" / "reference" / f"{name}.jpg", index + 21)
    for index, name in enumerate(VISTEL_TEST_IMAGES):
        _make_distinct(layout.root / "Vistel" / "test" / f"{name}.jpg", index + 31)


def test_identity_eye_merges_groups_sharing_identical_image(manifested_layout):
    layout = manifested_layout
    _make_fire_distinct(layout)
    reference_dir = layout.root / "FIRE" / "reference"
    shutil.copyfile(reference_dir / "A02_1.jpg", reference_dir / "A03_1.jpg")

    manifest_split = load_evaluation_split(layout, "FIRE")
    assert manifest_split.reference_groups == ("A01", "A02", "A03")

    eye_split = load_evaluation_split(layout, "FIRE", identity="eye")
    assert eye_split.query_groups == ("A01", "A02")
    assert eye_split.reference_groups == ("A01", "A02", "A02")
    assert [sample.image_id for sample in eye_split.references] == ["A01_1", "A02_1", "A03_1"]


def test_gallery_dedup_removes_query_identical_references(manifested_layout):
    layout = manifested_layout
    _make_vistel_distinct(layout)
    shutil.copyfile(
        layout.root / "Vistel" / "reference" / "vistel001_left_2.jpg",
        layout.root / "Vistel" / "test" / "vistel001_left_0.jpg",
    )

    full = load_evaluation_split(layout, "Vistel")
    assert [sample.image_id for sample in full.references] == [
        "vistel001_left_1",
        "vistel001_left_2",
        "vistel002_right_1",
    ]

    dedup = load_evaluation_split(layout, "Vistel", gallery="dedup")
    assert [sample.image_id for sample in dedup.references] == [
        "vistel001_left_1",
        "vistel002_right_1",
    ]
    assert dedup.reference_groups == ("vistel001_left", "vistel002_right")
    assert dedup.query_groups == ("vistel001_left", "vistel002_right")


def test_gallery_dedup_rejects_query_without_remaining_reference(manifested_layout):
    layout = manifested_layout
    _make_fire_distinct(layout)
    shutil.copyfile(
        layout.root / "FIRE" / "reference" / "A01_1.jpg",
        layout.root / "FIRE" / "test" / "A01_2.jpg",
    )
    with pytest.raises(ClosedSetError, match="missing from reference"):
        load_evaluation_split(layout, "FIRE", gallery="dedup")


def test_protocol_argument_validation(manifested_layout):
    with pytest.raises(ValueError, match="identity"):
        load_evaluation_split(manifested_layout, "FIRE", identity="other")
    with pytest.raises(ValueError, match="gallery"):
        load_evaluation_split(manifested_layout, "FIRE", gallery="other")


def test_cli_records_protocol_modes(manifested_layout, capsys):
    layout = manifested_layout
    _make_fire_distinct(layout)
    shutil.copyfile(
        layout.root / "FIRE" / "reference" / "A02_1.jpg",
        layout.root / "FIRE" / "reference" / "A03_1.jpg",
    )
    code = cli.main(
        [
            "--dataset-root",
            str(layout.root),
            "--dataset",
            "FIRE",
            "--method",
            "mock",
            "--identity",
            "eye",
            "--gallery",
            "full",
        ]
    )
    capsys.readouterr()
    assert code == 0
    import json

    report_path = layout.processed_dir / "evaluation" / "mock.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["protocol"]["identity_mode"] == "eye"
    assert report["protocol"]["gallery_mode"] == "full"
    assert report["datasets"]["FIRE"]["counts"]["query_identities"] == 2
    assert report["datasets"]["FIRE"]["counts"]["reference_identities"] == 2
