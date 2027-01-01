"""评测使用的数据记录类型。

身份标签（group_id）只保存在 EvaluationSplit 里，不放进交给方法适配器的
Sample。方法只应看到图片与路径；评测器负责把预测和标签对齐。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Sample:
    """方法需要的一张图片及其来源信息（不含身份标签）。"""

    dataset: str
    image_id: str
    source_split: str
    split: str
    image_path: Path
    vessel_path: Path | None
    fov_mask_path: Path | None
    landmarks_path: Path | None
    original_width: int
    original_height: int
    data_root: Path


@dataclass(frozen=True)
class EvaluationSplit:
    """一次闭集身份识别评测的图库、查询及对应身份。"""

    dataset: str
    queries: tuple[Sample, ...]
    references: tuple[Sample, ...]
    query_groups: tuple[str, ...]
    reference_groups: tuple[str, ...]
