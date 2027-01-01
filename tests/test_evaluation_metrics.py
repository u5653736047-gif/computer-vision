from __future__ import annotations

import json

import numpy as np
import pytest

from evaluation.metrics import (
    MetricConfig,
    compute_metrics,
    equal_error_rate,
    evaluate_scores,
    roc_auc,
    tar_at_far,
    verification_metrics,
)


def test_metric_config_validates_and_normalises():
    config = MetricConfig(top_k=(10, 1, 5), group_aggregation="MAX", far_targets=(0.05, 0.01))
    assert config.top_k == (1, 5, 10)
    assert config.group_aggregation == "max"
    assert config.far_targets == (0.01, 0.05)

    with pytest.raises(ValueError):
        MetricConfig(top_k=())
    with pytest.raises(ValueError):
        MetricConfig(top_k=(1, 0))
    with pytest.raises(ValueError):
        MetricConfig(top_k=(1, 1))
    with pytest.raises(ValueError):
        MetricConfig(group_aggregation="min")
    with pytest.raises(ValueError):
        MetricConfig(far_targets=(0.0,))
    with pytest.raises(ValueError):
        MetricConfig(far_targets=(1.0,))
    with pytest.raises(ValueError):
        MetricConfig(far_targets=(0.1, 0.1))


def test_group_aggregation_affects_group_level_only():
    scores = [[0.6, 0.0, 0.55]]
    query_groups = ["g1"]
    reference_groups = ["g1", "g1", "g2"]

    max_result = evaluate_scores(
        scores,
        query_groups,
        reference_groups,
        MetricConfig(top_k=(1, 2), group_aggregation="max", far_targets=(0.01,)),
    )
    mean_result = evaluate_scores(
        scores,
        query_groups,
        reference_groups,
        MetricConfig(top_k=(1, 2), group_aggregation="mean", far_targets=(0.01,)),
    )

    max_group = max_result["metrics"]["group_level"]
    mean_group = mean_result["metrics"]["group_level"]
    assert max_group["top1"] == 1.0
    assert max_group["top_k"] == {"1": 1.0, "2": 1.0}
    assert max_group["mAP"] == 1.0
    assert max_group["aggregation"] == "max"
    assert max_result["per_query"][0]["group_rank"] == 1
    assert max_result["per_query"][0]["predicted_group"] == "g1"

    assert mean_group["top1"] == 0.0
    assert mean_group["top_k"] == {"1": 0.0, "2": 1.0}
    assert mean_group["mAP"] == pytest.approx(0.5)
    assert mean_group["aggregation"] == "mean"
    assert mean_result["per_query"][0]["group_rank"] == 2
    assert mean_result["per_query"][0]["predicted_group"] == "g2"

    assert max_result["metrics"]["image_level"] == mean_result["metrics"]["image_level"]
    image_metrics = max_result["metrics"]["image_level"]
    assert image_metrics["top1"] == 1.0
    assert image_metrics["mAP"] == pytest.approx((1.0 + 2.0 / 3.0) / 2.0)


def test_retrieval_rank_two_and_top_k():
    result = evaluate_scores(
        [[0.4, 0.8]],
        ["g1"],
        ["g1", "g2"],
        MetricConfig(top_k=(1, 2), far_targets=(0.01,)),
    )
    group_metrics = result["metrics"]["group_level"]
    assert group_metrics["top1"] == 0.0
    assert group_metrics["top_k"] == {"1": 0.0, "2": 1.0}
    assert group_metrics["mAP"] == pytest.approx(0.5)
    assert result["per_query"][0]["group_rank"] == 2
    assert result["per_query"][0]["predicted_group"] == "g2"
    assert result["per_query"][0]["image_first_relevant_rank"] == 2


def test_perfect_scores_produce_perfect_metrics_and_json_safe_result():
    result = evaluate_scores(
        [[0.9, 0.2], [0.1, 0.8]],
        ["g1", "g2"],
        ["g1", "g2"],
        MetricConfig(top_k=(1, 5), far_targets=(0.01, 0.05)),
    )
    metrics = result["metrics"]
    assert metrics["group_level"]["top1"] == 1.0
    assert metrics["group_level"]["mAP"] == 1.0
    assert metrics["image_level"]["top1"] == 1.0
    assert metrics["image_level"]["mAP"] == 1.0
    assert metrics["verification"]["auc"] == 1.0
    assert metrics["verification"]["eer"] == 0.0
    assert metrics["verification"]["tar_at_far"] == {"0.01": 1.0, "0.05": 1.0}
    assert metrics["verification"]["pairs"] == {"same": 2, "different": 2}
    assert all(detail["group_rank"] == 1 for detail in result["per_query"])
    assert all(detail["image_first_relevant_rank"] == 1 for detail in result["per_query"])
    json.dumps(result)
    assert compute_metrics(
        [[0.9, 0.2], [0.1, 0.8]],
        ["g1", "g2"],
        ["g1", "g2"],
        MetricConfig(top_k=(1, 5), far_targets=(0.01, 0.05)),
    ) == metrics


def test_roc_auc_eer_and_tar_at_far_known_values():
    scores = np.array([0.1, 0.4, 0.35, 0.8])
    labels = np.array([0, 0, 1, 1], dtype=bool)

    assert roc_auc(scores, labels) == pytest.approx(0.75)
    assert equal_error_rate(scores, labels) == pytest.approx(0.5)
    assert tar_at_far(scores, labels, far_targets=(0.01, 0.1, 0.5)) == {
        "0.01": 0.5,
        "0.1": 0.5,
        "0.5": 1.0,
    }

    verification = verification_metrics(scores, labels, far_targets=(0.1,))
    assert verification["auc"] == pytest.approx(0.75)
    assert verification["eer"] == pytest.approx(0.5)
    assert verification["tar_at_far"] == {"0.1": 0.5}
    assert verification["pairs"] == {"same": 2, "different": 2}


def test_verification_metrics_with_ties_and_separable_scores():
    tied_scores = np.ones(4, dtype=np.float64)
    labels = np.array([0, 0, 1, 1], dtype=bool)
    assert roc_auc(tied_scores, labels) == pytest.approx(0.5)
    assert equal_error_rate(tied_scores, labels) == pytest.approx(0.5)
    assert tar_at_far(tied_scores, labels, far_targets=(0.01,)) == {"0.01": 0.0}

    perfect_scores = np.array([0.1, 0.2, 0.8, 0.9])
    assert roc_auc(perfect_scores, labels) == 1.0
    assert equal_error_rate(perfect_scores, labels) == 0.0
    assert tar_at_far(perfect_scores, labels, far_targets=(0.01,)) == {"0.01": 1.0}


def test_metric_validation_errors():
    with pytest.raises(ValueError, match="2-D"):
        evaluate_scores([0.1, 0.2], ["g1"], ["g1", "g2"])
    with pytest.raises(ValueError, match="shape"):
        evaluate_scores([[0.1]], ["g1"], ["g1", "g2"])
    with pytest.raises(ValueError, match="closed-set"):
        evaluate_scores([[0.1, 0.2]], ["g3"], ["g1", "g2"])
    with pytest.raises(ValueError, match="NaN"):
        evaluate_scores([[0.1, float("nan")]], ["g1"], ["g1", "g2"])
    with pytest.raises(ValueError, match="both same-identity"):
        verification_metrics([0.1, 0.2], [True, True])
    with pytest.raises(ValueError, match="same length"):
        verification_metrics([0.1, 0.2], [True])
    with pytest.raises(ValueError, match="empty"):
        verification_metrics([], [])
