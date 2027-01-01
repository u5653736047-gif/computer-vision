from __future__ import annotations

import sys
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[1]
for entry in (str(TESTS_DIR), str(REPO_ROOT)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from _support import create_synthetic_dataset, load_script  # noqa: E402
from preprocess.common.manifest import build_manifest, write_manifest  # noqa: E402
from preprocess.common.paths import DatasetLayout  # noqa: E402


@pytest.fixture(autouse=True)
def clean_dataset_root_environment(monkeypatch):
    """避免外部 FUNDUS_DATASET_ROOT 影响测试。"""
    monkeypatch.delenv("FUNDUS_DATASET_ROOT", raising=False)


@pytest.fixture
def make_dataset(tmp_path):
    def _make(name: str = "dataset") -> Path:
        return create_synthetic_dataset(tmp_path / name)

    return _make


@pytest.fixture
def tiny_dataset(make_dataset):
    return make_dataset()


@pytest.fixture
def manifested_layout(tiny_dataset):
    layout = DatasetLayout.from_env(tiny_dataset)
    layout.validate()
    rows, splits = build_manifest(layout)
    write_manifest(layout, rows, splits)
    return layout


@pytest.fixture
def keypoint_script():
    return load_script("preprocess/traditional/01_prepare_keypoint.py")


@pytest.fixture
def global_script():
    return load_script("preprocess/traditional/02_prepare_global.py")


@pytest.fixture
def build_cache_script():
    return load_script("preprocess/dl/01_build_cache.py")


@pytest.fixture
def compute_stats_script():
    return load_script("preprocess/dl/02_compute_stats.py")
