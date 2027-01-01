from __future__ import annotations

from pathlib import Path

import pytest

from preprocess.common.paths import (
    DATASET_ROOT_ENV,
    DEFAULT_DATASET_ROOT,
    EXPECTED_INPUT_DIRS,
    EXPECTED_INPUT_FILES,
    FIRE_CONTROL_POINTS_DIR_REL,
    FIRE_MASK_REL,
    DatasetLayout,
    DatasetLayoutError,
    fire_control_points_rel,
    fire_image_rel,
    resolve_dataset_root,
    vistel_image_rel,
    vistel_vessel_rel,
)


def test_resolve_dataset_root_priority(monkeypatch, tmp_path):
    env_root = tmp_path / "env_root"
    override = tmp_path / "override"

    monkeypatch.delenv(DATASET_ROOT_ENV, raising=False)
    assert resolve_dataset_root() == DEFAULT_DATASET_ROOT.resolve()

    monkeypatch.setenv(DATASET_ROOT_ENV, str(env_root))
    assert resolve_dataset_root() == env_root.resolve()

    assert resolve_dataset_root(override) == override.resolve()

    monkeypatch.setenv(DATASET_ROOT_ENV, "   ")
    assert resolve_dataset_root() == DEFAULT_DATASET_ROOT.resolve()


def test_relative_path_helpers():
    assert fire_image_rel("reference", "A01_1") == "FIRE/reference/A01_1.jpg"
    assert fire_image_rel("test", "A01_2") == "FIRE/test/A01_2.jpg"
    assert fire_control_points_rel("A01") == f"{FIRE_CONTROL_POINTS_DIR_REL}/control_points_A01_1_2.txt"
    assert vistel_image_rel("reference", "vistel001_left_1") == "Vistel/reference/vistel001_left_1.jpg"
    assert vistel_vessel_rel("test", "vistel001_left_0") == "Vistel/test_vessel/vistel001_left_0.png"

    with pytest.raises(ValueError, match="FIRE split"):
        fire_image_rel("train", "A01_1")
    with pytest.raises(ValueError, match="Vistel split"):
        vistel_image_rel("val", "vistel001_left_1")
    with pytest.raises(ValueError, match="Vistel split"):
        vistel_vessel_rel("val", "vistel001_left_1")


def test_dataset_layout_accessors(tmp_path):
    layout = DatasetLayout.from_env(tmp_path)
    assert layout.root == tmp_path.resolve()
    assert layout.fire_image("reference", "A01_1") == layout.root / "FIRE" / "reference" / "A01_1.jpg"
    assert layout.fire_control_points("A01") == layout.root / FIRE_CONTROL_POINTS_DIR_REL / "control_points_A01_1_2.txt"
    assert layout.vistel_image("test", "vistel001_left_0") == layout.root / "Vistel" / "test" / "vistel001_left_0.jpg"
    assert layout.vistel_vessel("reference", "vistel001_left_1") == layout.root / "Vistel" / "reference_vessel" / "vistel001_left_1.png"

    assert layout.fire_mask_path == layout.root / FIRE_MASK_REL
    assert layout.odfovea_path == layout.root / "origin_dataset" / "vistel_staff_fundus" / "odfovea.json"
    assert layout.manifest_csv_path == layout.processed_dir / "manifests" / "manifest.csv"
    assert layout.splits_json_path == layout.processed_dir / "manifests" / "splits.json"
    assert layout.audit_json_path == layout.processed_dir / "manifests" / "audit.json"
    assert layout.dl_cache_dir(512) == layout.processed_dir / "dl" / "cache" / "size512"
    assert layout.dl_cache_dir("768") == layout.processed_dir / "dl" / "cache" / "size768"
    assert layout.traditional_variant_dir("keypoint", "variant") == layout.processed_dir / "traditional" / "keypoint" / "variant"

    with pytest.raises(ValueError, match="image_size"):
        layout.dl_cache_dir(0)
    with pytest.raises(ValueError):
        layout.dl_cache_dir("not-an-int")
    with pytest.raises(ValueError, match="feature_class"):
        layout.traditional_variant_dir("unknown", "variant")


def test_missing_inputs_and_validate(tmp_path, tiny_dataset):
    missing_root = tmp_path / "does_not_exist"
    layout = DatasetLayout(missing_root)
    assert layout.missing_inputs() == ["."]
    with pytest.raises(DatasetLayoutError) as exc_info:
        layout.validate()
    assert str(missing_root) in str(exc_info.value)
    assert "Missing:" in str(exc_info.value)

    empty_root = tmp_path / "empty"
    empty_root.mkdir()
    empty_layout = DatasetLayout(empty_root)
    expected_missing = [f"{rel}/" for rel in EXPECTED_INPUT_DIRS] + list(EXPECTED_INPUT_FILES)
    assert empty_layout.missing_inputs() == expected_missing
    with pytest.raises(DatasetLayoutError, match="Missing:"):
        empty_layout.validate()

    complete_layout = DatasetLayout(tiny_dataset)
    assert complete_layout.missing_inputs() == []
    complete_layout.validate()

    complete_layout.fire_mask_path.unlink()
    assert complete_layout.missing_inputs() == [FIRE_MASK_REL]
    with pytest.raises(DatasetLayoutError, match=FIRE_MASK_REL):
        complete_layout.validate()


def test_ensure_output_dirs(tmp_path):
    layout = DatasetLayout(tmp_path)
    expected = [
        layout.processed_dir,
        layout.manifests_dir,
        layout.dl_dir / "cache",
        layout.traditional_dir,
    ]
    first = layout.ensure_output_dirs()
    assert first == expected
    assert all(directory.is_dir() for directory in first)

    second = layout.ensure_output_dirs()
    assert second == expected
    assert all(directory.is_dir() for directory in second)


def test_rel_abs_roundtrip_with_chinese_path(tmp_path):
    layout = DatasetLayout(tmp_path)
    target = tmp_path / "中文目录" / "子目录" / "图片.png"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"placeholder")

    rel = layout.rel(target)
    assert rel == "中文目录/子目录/图片.png"
    assert "\\" not in rel
    assert layout.abs(rel) == target.resolve()

    with pytest.raises(ValueError):
        layout.rel(tmp_path.parent / "outside.png")


def test_chinese_dataset_root_validates(make_dataset):
    root = make_dataset("眼底数据")
    layout = DatasetLayout(root)
    assert layout.missing_inputs() == []
    layout.validate()


def test_cli_reports_missing_layout(tmp_path, capsys):
    from preprocess.common import paths

    code = paths.main(["--dataset-root", str(tmp_path / "missing")])
    output = capsys.readouterr().out
    assert code == 1
    assert "Missing:" in output


def test_cli_complete_layout_and_create_output_dirs(tiny_dataset, capsys):
    from preprocess.common import paths

    layout = DatasetLayout(tiny_dataset)
    code = paths.main(["--dataset-root", str(tiny_dataset)])
    output = capsys.readouterr().out
    assert code == 0
    assert "input counts" in output
    assert "FIRE/reference" in output
    assert not layout.processed_dir.exists()

    code = paths.main(["--dataset-root", str(tiny_dataset), "--create-output-dirs"])
    output = capsys.readouterr().out
    assert code == 0
    assert "output dirs" in output
    assert layout.processed_dir.is_dir()
    assert layout.manifests_dir.is_dir()
    assert (layout.dl_dir / "cache").is_dir()
    assert layout.traditional_dir.is_dir()


def test_cli_uses_environment_variable(monkeypatch, tiny_dataset, capsys):
    from preprocess.common import paths

    monkeypatch.setenv(DATASET_ROOT_ENV, str(tiny_dataset))
    code = paths.main([])
    output = capsys.readouterr().out
    assert code == 0
    assert str(tiny_dataset.resolve()) in output
    assert Path(tiny_dataset).is_dir()
