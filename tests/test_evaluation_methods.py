from __future__ import annotations

import numpy as np
import pytest

from evaluation.data import load_evaluation_split
from evaluation.methods import FileSimilarityMethod, MockSimilarityMethod
from evaluation.methods.base import SimilarityMethod
from evaluation.runner import evaluate_dataset
from evaluation.similarity import load_similarity_npz, write_similarity_npz


def test_similarity_npz_roundtrip(tmp_path):
    path = tmp_path / "scores" / "FIRE.npz"
    scores = np.array([[0.9, 0.1], [0.2, 0.8]], dtype=np.float32)
    write_similarity_npz(path, ["A01_2", "A02_2"], ["A01_1", "A02_1"], scores)
    assert path.is_file()

    query_ids, reference_ids, loaded_scores = load_similarity_npz(path)
    assert query_ids.tolist() == ["A01_2", "A02_2"]
    assert reference_ids.tolist() == ["A01_1", "A02_1"]
    assert loaded_scores.dtype == np.float64
    np.testing.assert_array_equal(loaded_scores, scores.astype(np.float64))

    with pytest.raises(ValueError, match="duplicate"):
        write_similarity_npz(tmp_path / "dup.npz", ["q1", "q1"], ["r1"], np.zeros((2, 1)))
    with pytest.raises(ValueError, match="empty"):
        write_similarity_npz(tmp_path / "empty.npz", [], ["r1"], np.zeros((0, 1)))
    with pytest.raises(ValueError, match="shape"):
        write_similarity_npz(tmp_path / "shape.npz", ["q1"], ["r1", "r2"], np.zeros((1, 1)))
    with pytest.raises(ValueError, match="NaN"):
        write_similarity_npz(tmp_path / "nan.npz", ["q1"], ["r1"], np.array([[np.nan]]))

    with pytest.raises(FileNotFoundError, match="similarity file not found"):
        load_similarity_npz(tmp_path / "missing.npz")

    bad_keys = tmp_path / "bad_keys.npz"
    np.savez_compressed(bad_keys, query_ids=np.array(["q1"]), reference_ids=np.array(["r1"]))
    with pytest.raises(ValueError, match="missing keys"):
        load_similarity_npz(bad_keys)


def test_mock_method_is_reproducible_and_matches_interface(manifested_layout):
    split = load_evaluation_split(manifested_layout, "Vistel")
    method = MockSimilarityMethod(seed=11, name="random")
    assert isinstance(method, SimilarityMethod)

    scores = method.similarity(split.queries, split.references)
    assert scores.shape == (2, 3)
    assert np.isfinite(scores).all()
    assert scores.min() >= 0.0 and scores.max() <= 1.0
    np.testing.assert_array_equal(scores, method.similarity(split.queries, split.references))
    assert method.name == "random"


def test_file_method_reorders_ids_and_evaluates_perfectly(manifested_layout, tmp_path):
    layout = manifested_layout
    split = load_evaluation_split(layout, "FIRE")
    query_groups = np.asarray(split.query_groups, dtype=object)
    reference_groups = np.asarray(split.reference_groups, dtype=object)
    perfect = (query_groups[:, None] == reference_groups[None, :]).astype(np.float64)

    query_ids = [sample.image_id for sample in split.queries]
    reference_ids = [sample.image_id for sample in split.references]
    # 故意反序写出，验证适配器会按评测器要求的顺序重排行列。
    write_similarity_npz(
        tmp_path / "sim" / "FIRE.npz",
        list(reversed(query_ids)),
        list(reversed(reference_ids)),
        perfect[::-1, ::-1],
    )
    method = FileSimilarityMethod(tmp_path / "sim")
    assert method.name == "sim"

    payload = evaluate_dataset(layout, "FIRE", method)
    assert payload["metrics"]["group_level"]["top1"] == 1.0
    assert payload["metrics"]["group_level"]["mAP"] == 1.0
    assert payload["metrics"]["image_level"]["mAP"] == 1.0
    assert payload["metrics"]["verification"]["auc"] == 1.0


def test_file_method_reports_missing_file_and_id_mismatch(manifested_layout, tmp_path):
    layout = manifested_layout
    split = load_evaluation_split(layout, "FIRE")

    with pytest.raises(FileNotFoundError, match="FIRE.npz"):
        FileSimilarityMethod(tmp_path / "missing").similarity(split.queries, split.references)

    sim_dir = tmp_path / "bad_ids"
    write_similarity_npz(
        sim_dir / "FIRE.npz",
        [sample.image_id for sample in split.queries],
        [sample.image_id for sample in split.references][:-1],
        np.zeros((len(split.queries), len(split.references) - 1)),
    )
    with pytest.raises(ValueError, match="reference_ids"):
        FileSimilarityMethod(sim_dir).similarity(split.queries, split.references)
