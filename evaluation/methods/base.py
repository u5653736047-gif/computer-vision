"""方法适配器接口。

三种识别方法不必共用模型结构，但都必须提供一个 `similarity` 方法：

    scores = method.similarity(queries, references)

返回矩阵形状为 (len(queries), len(references))，数值越大表示越相似。
方法收到的是不带 group_id 标签的 Sample；请只根据图片内容打分。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np

from ..schema import Sample


@runtime_checkable
class SimilarityMethod(Protocol):
    """闭集身份识别方法的统一接口。"""

    name: str

    def similarity(
        self,
        queries: Sequence[Sample],
        references: Sequence[Sample],
    ) -> np.ndarray:
        """返回测试图对参考图库的相似度矩阵。"""
        ...
