"""框架自测用的随机相似度方法。"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..schema import Sample


class MockSimilarityMethod:
    """可复现的随机打分方法，只用于验证评测流程和接口。"""

    def __init__(self, seed: int = 0, name: str = "mock") -> None:
        self.name = str(name)
        self.seed = int(seed)

    def similarity(
        self,
        queries: Sequence[Sample],
        references: Sequence[Sample],
    ) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        return rng.random((len(queries), len(references)), dtype=np.float64)
