"""读取预计算相似度文件的方法适配器。

三种算法最省事的接入方式：每个数据集输出一个
`<similarities-dir>/<dataset>.npz`，然后使用本适配器。
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ..schema import Sample
from ..similarity import load_similarity_npz


class FileSimilarityMethod:
    """从标准 NPZ 相似度文件读取矩阵；按评测器要求的顺序重排行列。"""

    def __init__(self, directory: str | Path, name: str | None = None) -> None:
        self.directory = Path(directory)
        self.name = str(name or self.directory.name or "file")

    def similarity(
        self,
        queries: Sequence[Sample],
        references: Sequence[Sample],
    ) -> np.ndarray:
        if not queries:
            raise ValueError("no queries given to FileSimilarityMethod")
        datasets = {sample.dataset for sample in queries}
        if len(datasets) != 1:
            raise ValueError(f"a single call must contain one dataset, got {sorted(datasets)}")
        dataset = next(iter(datasets))

        path = self.directory / f"{dataset}.npz"
        query_ids, reference_ids, scores = load_similarity_npz(path)

        expected_queries = [sample.image_id for sample in queries]
        expected_references = [sample.image_id for sample in references]
        _check_ids(query_ids, expected_queries, "query_ids", path)
        _check_ids(reference_ids, expected_references, "reference_ids", path)

        row_order = {image_id: index for index, image_id in enumerate(query_ids.tolist())}
        col_order = {image_id: index for index, image_id in enumerate(reference_ids.tolist())}
        rows = np.array([row_order[image_id] for image_id in expected_queries], dtype=np.int64)
        columns = np.array(
            [col_order[image_id] for image_id in expected_references], dtype=np.int64
        )
        return scores[np.ix_(rows, columns)]


def _check_ids(
    stored_ids: np.ndarray,
    expected_ids: list[str],
    column: str,
    path: Path,
) -> None:
    stored = set(stored_ids.tolist())
    expected = set(expected_ids)
    if stored == expected:
        return
    missing = sorted(expected - stored)
    extra = sorted(stored - expected)
    raise ValueError(
        f"{path}: {column} do not match the evaluation split; "
        f"missing={missing[:10]}{'...' if len(missing) > 10 else ''}, "
        f"extra={extra[:10]}{'...' if len(extra) > 10 else ''}"
    )
