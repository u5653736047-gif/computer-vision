"""闭集身份识别评测的数据入口。

图库（gallery）取 manifest 中 source_split == "reference" 的全部参考图，
包含 train 与 val 两种 split；查询（query）取 source_split == "test" 的测试图。
身份标签使用 manifest 的 group_id。
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

from preprocess.common.manifest import load_manifest
from preprocess.common.paths import DatasetLayout

from .schema import EvaluationSplit, Sample

DATASETS = ("FIRE", "Vistel")


class ClosedSetError(ValueError):
    """测试图身份不在参考图库中时抛出。"""


def _optional_path(layout: DatasetLayout, value: object) -> Path | None:
    text = str(value or "").strip()
    if not text:
        return None
    return layout.abs(text)


def _sample_from_row(layout: DatasetLayout, row: dict[str, object]) -> Sample:
    return Sample(
        dataset=str(row["dataset"]),
        image_id=str(row["image_id"]),
        source_split=str(row["source_split"]),
        split=str(row["split"]),
        image_path=layout.abs(str(row["image_path"])),
        vessel_path=_optional_path(layout, row["vessel_path"]),
        fov_mask_path=_optional_path(layout, row["fov_mask_path"]),
        landmarks_path=_optional_path(layout, row["landmarks_path"]),
        original_width=int(row["original_width"]),
        original_height=int(row["original_height"]),
        data_root=layout.root,
    )


def validate_closed_set(
    query_groups: Sequence[str],
    reference_groups: Sequence[str],
    dataset: str | None = None,
) -> None:
    """确认每张测试图的身份都出现在参考图库中。"""
    if not query_groups:
        raise ValueError("no query samples: the dataset has no test images")
    if not reference_groups:
        raise ValueError("no reference samples: the dataset has no reference images")

    missing = sorted(set(query_groups) - set(reference_groups))
    if missing:
        prefix = f"{dataset}: " if dataset else ""
        raise ClosedSetError(
            f"{prefix}not a closed-set split; test identities missing from reference: "
            f"{missing[:10]}{'...' if len(missing) > 10 else ''}"
        )


def load_evaluation_split(layout: DatasetLayout, dataset: str) -> EvaluationSplit:
    """从 manifest.csv 中构建某个数据集的查询/图库划分。"""
    if not layout.manifest_csv_path.is_file():
        raise FileNotFoundError(
            f"manifest not found: {layout.manifest_csv_path}; "
            "run preprocess/common/manifest.py first"
        )

    rows = load_manifest(layout)
    dataset_rows = [row for row in rows if str(row["dataset"]) == dataset]
    if not dataset_rows:
        available = sorted({str(row["dataset"]) for row in rows})
        raise ValueError(f"dataset {dataset!r} not found in manifest; available: {available}")

    references = sorted(
        (row for row in dataset_rows if str(row["source_split"]) == "reference"),
        key=lambda row: str(row["image_id"]),
    )
    queries = sorted(
        (row for row in dataset_rows if str(row["source_split"]) == "test"),
        key=lambda row: str(row["image_id"]),
    )
    if not references:
        raise ValueError(f"{dataset}: no reference images in manifest")
    if not queries:
        raise ValueError(f"{dataset}: no test images in manifest")

    query_groups = tuple(str(row["group_id"]) for row in queries)
    reference_groups = tuple(str(row["group_id"]) for row in references)
    validate_closed_set(query_groups, reference_groups, dataset)

    return EvaluationSplit(
        dataset=dataset,
        queries=tuple(_sample_from_row(layout, row) for row in queries),
        references=tuple(_sample_from_row(layout, row) for row in references),
        query_groups=query_groups,
        reference_groups=reference_groups,
    )


def available_datasets(layout: DatasetLayout) -> tuple[str, ...]:
    """返回 manifest 中实际出现的数据集名称（按名称排序）。"""
    if not layout.manifest_csv_path.is_file():
        raise FileNotFoundError(
            f"manifest not found: {layout.manifest_csv_path}; "
            "run preprocess/common/manifest.py first"
        )
    rows = load_manifest(layout)
    return tuple(sorted({str(row["dataset"]) for row in rows}))


def normalize_datasets(datasets: Iterable[str] | None) -> tuple[str, ...]:
    """把用户传入的数据集列表规范化为去重后的顺序元组。"""
    if datasets is None:
        return DATASETS
    selected = []
    for dataset in datasets:
        name = str(dataset)
        if name not in selected:
            selected.append(name)
    if not selected:
        raise ValueError("at least one dataset is required")
    return tuple(selected)
