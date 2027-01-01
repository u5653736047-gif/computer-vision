from __future__ import annotations

import json

import numpy as np
import pytest

from evaluation.data import load_evaluation_split
from evaluation.methods import MockSimilarityMethod
from evaluation.runner import evaluate_all, evaluate_dataset, write_report
from preprocess.common.manifest import load_manifest


def _group_map(layout):
    rows = load_manifest(layout)
    return {(str(row["dataset"]), str(row["image_id"])): str(row["group_id"]) for row in rows}


class PerfectMethod:
    name = "perfect"

    def __init__(self, group_by_sample):
        self.group_by_sample = group_by_sample

    def similarity(self, queries, references):
        query_groups = np.asarray(
            [self.group_by_sample[(sample.dataset, sample.image_id)] for sample in queries],
            dtype=object,
        )
        reference_groups = np.asarray(
            [self.group_by_sample[(sample.dataset, sample.image_id)] for sample in references],
            dtype=object,
        )
        return (query_groups[:, None] == reference_groups[None, :]).astype(np.float64)


class BadShapeMethod:
    name = "bad_shape"

    def similarity(self, queries, references):
        return np.zeros((1, 1), dtype=np.float64)


class NaNMethod:
    name = "nan"

    def similarity(self, queries, references):
        return np.full((len(queries), len(references)), np.nan, dtype=np.float64)


def test_evaluate_all_with_perfect_method(manifested_layout):
    layout = manifested_layout
    report = evaluate_all(layout, PerfectMethod(_group_map(layout)))

    assert report["schema_version"] == 1
    assert report["task"] == "closed_set_identification"
    assert report["method"] == "perfect"
    assert report["protocol"]["gallery"] == "all reference rows (train + val)"
    assert report["protocol"]["queries"] == "test rows"
    assert report["protocol"]["group_aggregation"] == "max"
    assert report["protocol"]["top_k"] == [1, 5, 10]
    assert report["protocol"]["far_targets"] == [0.01, 0.05]
    assert report["protocol"]["closed_set"] is True
    assert set(report["datasets"]) == {"FIRE", "Vistel"}

    fire = report["datasets"]["FIRE"]
    assert fire["dataset"] == "FIRE"
    assert fire["counts"]["queries"] == 2
    assert fire["counts"]["references"] == 3
    assert fire["counts"]["query_identities"] == 2
    assert fire["counts"]["reference_identities"] == 3
    assert fire["counts"]["reference_train"] == 2
    assert fire["counts"]["reference_val"] == 1
    assert fire["counts"]["unqueried_reference_identities"] == 1
    assert fire["metrics"]["group_level"]["top1"] == 1.0
    assert fire["metrics"]["group_level"]["mAP"] == 1.0
    assert fire["metrics"]["image_level"]["top1"] == 1.0
    assert fire["metrics"]["verification"]["auc"] == 1.0
    assert fire["metrics"]["verification"]["eer"] == 0.0
    assert fire["metrics"]["verification"]["pairs"] == {"same": 2, "different": 4}
    assert len(fire["per_query"]) == 2
    assert all(detail["group_rank"] == 1 for detail in fire["per_query"])
    assert all(detail["image_first_relevant_rank"] == 1 for detail in fire["per_query"])

    vistel = report["datasets"]["Vistel"]
    assert vistel["counts"]["queries"] == 2
    assert vistel["counts"]["references"] == 3
    assert vistel["counts"]["reference_identities"] == 2
    assert vistel["counts"]["unqueried_reference_identities"] == 0
    assert vistel["counts"]["reference_train"] + vistel["counts"]["reference_val"] == 3
    assert vistel["counts"]["reference_train"] >= 1
    assert vistel["counts"]["reference_val"] >= 1
    assert vistel["metrics"]["verification"]["pairs"] == {"same": 3, "different": 3}
    assert vistel["metrics"]["image_level"]["top1"] == 1.0
    assert vistel["metrics"]["group_level"]["top1"] == 1.0
    assert all(detail["group_rank"] == 1 for detail in vistel["per_query"])
    json.dumps(report)


def test_evaluate_dataset_returns_single_dataset_payload(manifested_layout):
    layout = manifested_layout
    payload = evaluate_dataset(layout, "FIRE", PerfectMethod(_group_map(layout)))
    assert payload["dataset"] == "FIRE"
    assert payload["counts"]["queries"] == 2
    assert payload["metrics"]["group_level"]["top1"] == 1.0


def test_runner_uses_mock_similarity_method(manifested_layout):
    method = MockSimilarityMethod(seed=7, name="mock_a")
    payload = evaluate_dataset(manifested_layout, "FIRE", method)
    assert payload["metrics"]["group_level"]["top_k"].keys() == {"1", "5", "10"}
    scores = method.similarity(
        load_evaluation_split(manifested_layout, "FIRE").queries,
        load_evaluation_split(manifested_layout, "FIRE").references,
    )
    assert scores.shape == (2, 3)
    np.testing.assert_array_equal(
        scores,
        MockSimilarityMethod(seed=7).similarity(
            load_evaluation_split(manifested_layout, "FIRE").queries,
            load_evaluation_split(manifested_layout, "FIRE").references,
        ),
    )


@pytest.mark.parametrize("method", [BadShapeMethod(), NaNMethod()])
def test_runner_rejects_invalid_scores(manifested_layout, method):
    with pytest.raises(ValueError):
        evaluate_dataset(manifested_layout, "FIRE", method)


def test_write_report_writes_json_with_trailing_newline(tmp_path):
    report = {"b": 1, "a": {"中文": "值"}}
    path = tmp_path / "nested" / "report.json"
    result = write_report(report, path)
    assert result == path
    text = path.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert json.loads(text) == report
    assert "中文" in text
