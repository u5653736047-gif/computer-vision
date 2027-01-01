"""闭集身份识别的检索指标与成对验证指标。

约定：

- scores 形状为 (查询数, 参考图数)，数值越大表示越相似；
- 身份标签是 manifest 的 group_id；
- 组级（group_level）先把同一只眼/同一个 group 的多张参考图聚合成一个分数，
  再对 group 排名；图像级（image_level）直接在参考图之间排名；
- AUC / EER / TAR@FAR 使用全部“测试图-参考图”成对分数，标签由两边
  group_id 是否相同决定。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class MetricConfig:
    """指标计算配置。"""

    top_k: tuple[int, ...] = (1, 5, 10)
    group_aggregation: str = "max"
    far_targets: tuple[float, ...] = (0.01, 0.05)

    def __post_init__(self) -> None:
        top_k = tuple(int(value) for value in self.top_k)
        if not top_k or any(value <= 0 for value in top_k):
            raise ValueError("top_k must contain positive integers")
        if len(set(top_k)) != len(top_k):
            raise ValueError("top_k must not contain duplicates")

        aggregation = str(self.group_aggregation).strip().lower()
        if aggregation not in ("max", "mean"):
            raise ValueError("group_aggregation must be 'max' or 'mean'")

        far_targets = tuple(float(value) for value in self.far_targets)
        if not far_targets:
            raise ValueError("far_targets must not be empty")
        if any((not np.isfinite(value)) or not (0.0 < value < 1.0) for value in far_targets):
            raise ValueError("far_targets must be in (0, 1)")
        if len(set(far_targets)) != len(far_targets):
            raise ValueError("far_targets must not contain duplicates")

        object.__setattr__(self, "top_k", tuple(sorted(top_k)))
        object.__setattr__(self, "group_aggregation", aggregation)
        object.__setattr__(self, "far_targets", tuple(sorted(far_targets)))


DEFAULT_METRIC_CONFIG = MetricConfig()


def _prepare_scores(
    scores: np.ndarray | Sequence[Sequence[float]],
    query_groups: Sequence[str],
    reference_groups: Sequence[str],
) -> tuple[np.ndarray, tuple[str, ...], tuple[str, ...]]:
    array = np.asarray(scores, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"scores must be a 2-D matrix, got shape {array.shape}")

    query_labels = tuple(str(group) for group in query_groups)
    reference_labels = tuple(str(group) for group in reference_groups)
    if array.shape != (len(query_labels), len(reference_labels)):
        raise ValueError(
            "scores shape must be (n_queries, n_references): "
            f"got {array.shape}, expected {(len(query_labels), len(reference_labels))}"
        )
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError("scores matrix must not be empty")
    if not np.isfinite(array).all():
        raise ValueError("scores contain NaN or infinite values")

    missing = sorted(set(query_labels) - set(reference_labels))
    if missing:
        raise ValueError(
            "not a closed-set split; query identities missing from reference: "
            f"{missing[:10]}{'...' if len(missing) > 10 else ''}"
        )
    return array, query_labels, reference_labels


def _group_score_matrix(
    scores: np.ndarray,
    reference_groups: tuple[str, ...],
    aggregation: str,
) -> tuple[tuple[str, ...], np.ndarray]:
    group_names = tuple(sorted(set(reference_groups)))
    columns: list[list[int]] = [
        [index for index, group in enumerate(reference_groups) if group == name]
        for name in group_names
    ]
    matrix = np.empty((scores.shape[0], len(group_names)), dtype=np.float64)
    for position, indices in enumerate(columns):
        values = scores[:, indices]
        if aggregation == "max":
            matrix[:, position] = values.max(axis=1)
        else:
            matrix[:, position] = values.mean(axis=1)
    return group_names, matrix


def _top_k_accuracy(ranks: np.ndarray, top_k: Sequence[int]) -> dict[str, float]:
    return {str(k): float(np.mean(ranks <= int(k))) for k in top_k}


def _roc_points(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """返回 ROC 折点，按阈值从高到低排列，包含 (0,0) 与 (1,1)。"""
    score_array = np.asarray(scores, dtype=np.float64)
    label_array = np.asarray(labels, dtype=bool)
    if score_array.ndim != 1 or label_array.ndim != 1:
        raise ValueError("scores and labels must be one-dimensional")
    if score_array.shape != label_array.shape:
        raise ValueError("scores and labels must have the same length")
    if score_array.size == 0:
        raise ValueError("empty verification score list")
    if not np.isfinite(score_array).all():
        raise ValueError("verification scores contain NaN or infinite values")

    positives = int(label_array.sum())
    negatives = int(label_array.size - positives)
    if positives == 0 or negatives == 0:
        raise ValueError("verification metrics need both same-identity and different-identity pairs")

    order = np.argsort(-score_array, kind="stable")
    sorted_scores = score_array[order]
    sorted_labels = label_array[order]
    cumulative_pos = np.cumsum(sorted_labels, dtype=np.int64)
    cumulative_neg = np.cumsum(~sorted_labels, dtype=np.int64)
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores) != 0), sorted_scores.size - 1]

    fpr = np.r_[0.0, cumulative_neg[ends] / float(negatives)]
    tpr = np.r_[0.0, cumulative_pos[ends] / float(positives)]
    return fpr, tpr


def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """两两验证（同一身份 vs 不同身份）的 ROC AUC，支持相同分数。"""
    fpr, tpr = _roc_points(scores, labels)
    area = np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2.0)
    return float(area)


def equal_error_rate(scores: np.ndarray, labels: np.ndarray) -> float:
    """等错误率：ROC 上 FAR 与 FRR 相等的点（必要时线性插值）。"""
    fpr, tpr = _roc_points(scores, labels)
    false_negative_rate = 1.0 - tpr
    difference = fpr - false_negative_rate

    exact = np.flatnonzero(np.abs(difference) <= 1e-12)
    if exact.size:
        return float(fpr[int(exact[0])])

    crossing = np.flatnonzero(np.sign(difference[:-1]) * np.sign(difference[1:]) < 0)
    if crossing.size == 0:
        raise ValueError("could not locate the EER point on the ROC curve")
    index = int(crossing[0])
    alpha = -difference[index] / (difference[index + 1] - difference[index])
    return float(fpr[index] + alpha * (fpr[index + 1] - fpr[index]))


def _normalise_far_targets(far_targets: Sequence[float]) -> tuple[float, ...]:
    targets = tuple(float(value) for value in far_targets)
    if not targets:
        raise ValueError("far_targets must not be empty")
    if any((not np.isfinite(value)) or not (0.0 < value < 1.0) for value in targets):
        raise ValueError("far_targets must be in (0, 1)")
    if len(set(targets)) != len(targets):
        raise ValueError("far_targets must not contain duplicates")
    return tuple(sorted(targets))


def tar_at_far(
    scores: np.ndarray, labels: np.ndarray, far_targets: Sequence[float] = (0.01, 0.05)
) -> dict[str, float]:
    """在可达 ROC 工作点上计算 TAR@FAR：FAR 不超过目标值的最大 TPR。"""
    fpr, tpr = _roc_points(scores, labels)
    targets = _normalise_far_targets(far_targets)
    result: dict[str, float] = {}
    for target in targets:
        mask = fpr <= target
        result[f"{target:g}"] = float(tpr[mask].max()) if mask.any() else 0.0
    return result


def verification_metrics(
    scores: np.ndarray,
    labels: np.ndarray,
    far_targets: Sequence[float] = (0.01, 0.05),
) -> dict[str, object]:
    """成对身份验证指标：AUC、EER、TAR@FAR，以及正负样本对数。"""
    pair_scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    pair_labels = np.asarray(labels, dtype=bool).reshape(-1)
    if pair_scores.shape != pair_labels.shape:
        raise ValueError("verification scores and labels must have the same length")
    fpr, tpr = _roc_points(pair_scores, pair_labels)
    targets = _normalise_far_targets(far_targets)
    tar_values: dict[str, float] = {}
    for target in targets:
        mask = fpr <= target
        tar_values[f"{target:g}"] = float(tpr[mask].max()) if mask.any() else 0.0

    positives = int(pair_labels.sum())
    negatives = int(pair_labels.size - positives)
    return {
        "auc": roc_auc(pair_scores, pair_labels),
        "eer": equal_error_rate(pair_scores, pair_labels),
        "tar_at_far": tar_values,
        "pairs": {"same": positives, "different": negatives},
    }


def evaluate_scores(
    scores: np.ndarray | Sequence[Sequence[float]],
    query_groups: Sequence[str],
    reference_groups: Sequence[str],
    config: MetricConfig = DEFAULT_METRIC_CONFIG,
) -> dict[str, object]:
    """计算闭集身份识别的全部检索指标与成对验证指标。"""
    array, query_labels, reference_labels = _prepare_scores(
        scores, query_groups, reference_groups
    )

    group_names, group_scores = _group_score_matrix(
        array, reference_labels, config.group_aggregation
    )
    group_order = np.argsort(-group_scores, axis=1, kind="stable")
    group_index = {name: index for index, name in enumerate(group_names)}
    true_group_indices = np.array([group_index[label] for label in query_labels], dtype=np.int64)
    group_matches = group_order == true_group_indices[:, None]
    if not group_matches.any(axis=1).all():
        raise ValueError("at least one query has no candidate group")
    group_ranks = group_matches.argmax(axis=1) + 1
    predicted_groups = [group_names[int(index)] for index in group_order[:, 0]]

    image_order = np.argsort(-array, axis=1, kind="stable")
    reference_labels_array = np.asarray(reference_labels, dtype=object)
    query_labels_array = np.asarray(query_labels, dtype=object)
    image_relevant = reference_labels_array[image_order] == query_labels_array[:, None]
    relevant_counts = image_relevant.sum(axis=1)
    if not (relevant_counts > 0).all():
        raise ValueError("at least one query has no relevant reference image")
    image_first_ranks = image_relevant.argmax(axis=1) + 1
    positions = np.arange(1, array.shape[1] + 1, dtype=np.float64)[None, :]
    cumulative = np.cumsum(image_relevant, axis=1)
    precision = cumulative / positions
    average_precision = (precision * image_relevant).sum(axis=1) / relevant_counts
    image_top_groups = [reference_labels[int(index)] for index in image_order[:, 0]]

    pair_labels = (query_labels_array[:, None] == reference_labels_array[None, :]).reshape(-1)
    pair_verification = verification_metrics(
        array.reshape(-1), pair_labels, far_targets=config.far_targets
    )

    group_metrics: dict[str, object] = {
        "top1": float(np.mean(group_ranks == 1)),
        "top_k": _top_k_accuracy(group_ranks, config.top_k),
        "mAP": float(np.mean(1.0 / group_ranks)),
        "aggregation": config.group_aggregation,
    }
    image_metrics: dict[str, object] = {
        "top1": float(np.mean(image_first_ranks == 1)),
        "top_k": _top_k_accuracy(image_first_ranks, config.top_k),
        "mAP": float(average_precision.mean()),
    }

    per_query = [
        {
            "group_rank": int(group_ranks[index]),
            "predicted_group": predicted_groups[index],
            "image_first_relevant_rank": int(image_first_ranks[index]),
            "image_top_group": image_top_groups[index],
        }
        for index in range(len(query_labels))
    ]

    return {
        "metrics": {
            "group_level": group_metrics,
            "image_level": image_metrics,
            "verification": pair_verification,
        },
        "per_query": per_query,
    }


def compute_metrics(
    scores: np.ndarray | Sequence[Sequence[float]],
    query_groups: Sequence[str],
    reference_groups: Sequence[str],
    config: MetricConfig = DEFAULT_METRIC_CONFIG,
) -> dict[str, object]:
    """只返回指标字典（不返回逐查询明细）。"""
    return evaluate_scores(scores, query_groups, reference_groups, config)["metrics"]
