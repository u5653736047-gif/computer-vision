"""把关键点匹配包装成 evaluation 闭集评测的 SimilarityMethod。

方法收到的是不含身份标签的 Sample，只根据图像内容打分：
对每张查询图与每张参考图计算 RANSAC 内点数归一化分数 score_norm，
返回形状为 (len(queries), len(references)) 的相似度矩阵。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from evaluation.schema import Sample
from preprocess.common.paths import DatasetLayout

from .descriptors import (
    DescriptorConfig,
    DescriptorRecord,
    ensure_descriptor_dir,
    extract_descriptors_for_sample,
    load_descriptor,
    save_descriptor,
)
from .matching import MatchConfig, score_pair

SCORE_KEYS = ("score_raw", "score_norm", "n_matches", "n_inliers")


class KeypointSimilarityMethod:
    """M1 SIFT / M2 血管骨架关键点匹配的评测适配器。"""

    def __init__(
        self,
        config: DescriptorConfig | None = None,
        *,
        match_config: MatchConfig | None = None,
        layout: DatasetLayout | None = None,
        name: str | None = None,
        auto_extract: bool = True,
        progress: Callable[[str], None] | None = None,
    ) -> None:
        self.config = config or DescriptorConfig()
        self.match_config = match_config or MatchConfig()
        self.layout = layout
        self.name = str(name or f"keypoint_{self.config.method}")
        self.auto_extract = bool(auto_extract)
        self.progress = progress
        self._cache: dict[tuple[str, str, str], DescriptorRecord] = {}

    def _resolve_layout(self, queries: Sequence[Sample]) -> DatasetLayout:
        if self.layout is not None:
            return self.layout
        return DatasetLayout.from_env(str(queries[0].data_root))

    def _record_for(self, layout: DatasetLayout, sample: Sample) -> DescriptorRecord:
        key = (str(sample.dataset), str(sample.source_split), str(sample.image_id))
        if key in self._cache:
            return self._cache[key]
        directory = ensure_descriptor_dir(layout, str(sample.dataset), self.config)
        path = directory / f"{sample.image_id}.npz"
        if path.is_file():
            record = load_descriptor(path)
        elif self.auto_extract:
            record = extract_descriptors_for_sample(
                layout,
                dataset=str(sample.dataset),
                source_split=str(sample.source_split),
                image_id=str(sample.image_id),
                vessel_path=sample.vessel_path,
                config=self.config,
            )
            save_descriptor(path, record)
        else:
            raise FileNotFoundError(
                f"descriptor cache not found: {path}; "
                "run 'python -m methods.keypoint extract' first"
            )
        self._cache[key] = record
        return record

    def score_matrices(
        self,
        queries: Sequence[Sample],
        references: Sequence[Sample],
    ) -> dict[str, np.ndarray]:
        """返回 score_raw / score_norm / n_matches / n_inliers 四个矩阵。"""
        query_list = list(queries)
        reference_list = list(references)
        if not query_list or not reference_list:
            raise ValueError("queries and references must be non-empty")
        datasets = {str(sample.dataset) for sample in query_list} | {
            str(sample.dataset) for sample in reference_list
        }
        if len(datasets) != 1:
            raise ValueError(f"a single call must contain one dataset, got {sorted(datasets)}")

        layout = self._resolve_layout(query_list)
        query_records = [self._record_for(layout, sample) for sample in query_list]
        reference_records = [self._record_for(layout, sample) for sample in reference_list]

        n_query = len(query_records)
        n_reference = len(reference_records)
        matrices = {
            key: np.zeros((n_query, n_reference), dtype=np.float32) for key in SCORE_KEYS
        }
        for i, query in enumerate(query_list):
            q_record = query_records[i]
            for j, reference in enumerate(reference_list):
                if query.image_id == reference.image_id:
                    continue
                r_record = reference_records[j]
                row = score_pair(
                    q_record.desc,
                    r_record.desc,
                    q_record.pts,
                    r_record.pts,
                    self.match_config,
                )
                for key in SCORE_KEYS:
                    matrices[key][i, j] = row[key]
            if self.progress is not None and (
                (i + 1) % 10 == 0 or i == n_query - 1
            ):
                self.progress(
                    f"[{query.dataset}/{self.name}] {i + 1}/{n_query} queries scored"
                )
        return matrices

    def similarity(
        self,
        queries: Sequence[Sample],
        references: Sequence[Sample],
    ) -> np.ndarray:
        """评测接口：返回 score_norm 相似度矩阵（越大越相似）。"""
        return self.score_matrices(queries, references)["score_norm"].astype(np.float64)
