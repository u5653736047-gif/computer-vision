"""闭集身份识别评测运行器。"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from preprocess.common.paths import DatasetLayout

from .data import load_evaluation_split, normalize_datasets
from .metrics import DEFAULT_METRIC_CONFIG, MetricConfig, evaluate_scores
from .schema import EvaluationSplit
from .methods.base import SimilarityMethod


def _method_name(method: SimilarityMethod) -> str:
    return str(getattr(method, "name", type(method).__name__))


def _evaluate_split(
    split: EvaluationSplit,
    method: SimilarityMethod,
    metric_config: MetricConfig,
) -> dict[str, Any]:
    scores = method.similarity(split.queries, split.references)
    result = evaluate_scores(
        scores,
        split.query_groups,
        split.reference_groups,
        metric_config,
    )
    details = result["per_query"]
    per_query = [
        {
            "image_id": query.image_id,
            "group_id": group_id,
            **detail,
        }
        for query, group_id, detail in zip(split.queries, split.query_groups, details)
    ]

    query_identity_set = set(split.query_groups)
    reference_identity_set = set(split.reference_groups)
    counts = {
        "queries": len(split.queries),
        "references": len(split.references),
        "query_identities": len(query_identity_set),
        "reference_identities": len(reference_identity_set),
        "reference_train": sum(1 for sample in split.references if sample.split == "train"),
        "reference_val": sum(1 for sample in split.references if sample.split == "val"),
        "unqueried_reference_identities": len(reference_identity_set - query_identity_set),
    }
    return {
        "dataset": split.dataset,
        "counts": counts,
        "metrics": result["metrics"],
        "per_query": per_query,
    }


def evaluate_dataset(
    layout: DatasetLayout,
    dataset: str,
    method: SimilarityMethod,
    metric_config: MetricConfig = DEFAULT_METRIC_CONFIG,
    *,
    identity: str = "manifest",
    gallery: str = "full",
) -> dict[str, Any]:
    """评测一个数据集（图库=reference，查询=test）。"""
    split = load_evaluation_split(layout, dataset, identity=identity, gallery=gallery)
    return _evaluate_split(split, method, metric_config)


def evaluate_all(
    layout: DatasetLayout,
    method: SimilarityMethod,
    datasets: Iterable[str] | None = None,
    metric_config: MetricConfig = DEFAULT_METRIC_CONFIG,
    *,
    identity: str = "manifest",
    gallery: str = "full",
) -> dict[str, Any]:
    """评测一个或多个数据集并返回可直接写 JSON 的报告。"""
    selected = normalize_datasets(datasets)
    dataset_reports = {
        dataset: evaluate_dataset(
            layout, dataset, method, metric_config, identity=identity, gallery=gallery
        )
        for dataset in selected
    }
    gallery_note = (
        "all reference rows (train + val)"
        if gallery == "full"
        else "reference rows excluding images identical to any query"
    )
    identity_note = (
        "manifest group_id"
        if identity == "manifest"
        else "group_id merged across byte-identical images (eye-equivalence)"
    )
    return {
        "schema_version": 1,
        "task": "closed_set_identification",
        "method": _method_name(method),
        "protocol": {
            "gallery": gallery_note,
            "gallery_mode": gallery,
            "queries": "test rows",
            "score_direction": "higher_is_more_similar",
            "identity_label": identity_note,
            "identity_mode": identity,
            "group_aggregation": metric_config.group_aggregation,
            "group_aggregation_note": (
                "group-level ranking aggregates reference scores of one identity; "
                "image-level ranking uses reference images directly"
            ),
            "top_k": list(metric_config.top_k),
            "far_targets": list(metric_config.far_targets),
            "closed_set": True,
        },
        "datasets": dataset_reports,
    }


def write_report(report: Mapping[str, Any], path: str | Path) -> Path:
    """把评测报告按稳定格式写入 JSON。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return target
