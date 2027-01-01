"""方法之间的标准相似度文件格式。

每个数据集一个 `.npz` 文件：

    query_ids:      一维字符串数组，长度 = 测试图数量
    reference_ids:  一维字符串数组，长度 = 参考图数量
    scores:         二维 float 数组，形状 = (len(query_ids), len(reference_ids))

scores[i, j] 表示第 i 张测试图与第 j 张参考图的相似度，越大越相似。
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

SIMILARITY_KEYS = ("query_ids", "reference_ids", "scores")


def _validate_ids(ids: Sequence[str], name: str) -> np.ndarray:
    array = np.asarray([str(value) for value in ids], dtype=str)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional list of image ids")
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    if any(not str(value).strip() for value in array):
        raise ValueError(f"{name} contains an empty image id")
    if len(set(array.tolist())) != array.size:
        raise ValueError(f"{name} contains duplicate image ids")
    return array


def _validate_matrix(scores: np.ndarray, query_ids: np.ndarray, reference_ids: np.ndarray) -> np.ndarray:
    array = np.asarray(scores, dtype=np.float64)
    expected_shape = (query_ids.size, reference_ids.size)
    if array.ndim != 2 or array.shape != expected_shape:
        raise ValueError(f"scores must have shape {expected_shape}, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("scores contain NaN or infinite values")
    return array


def write_similarity_npz(
    path: str | Path,
    query_ids: Sequence[str],
    reference_ids: Sequence[str],
    scores: np.ndarray,
) -> Path:
    """校验并写入标准相似度文件。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    q_ids = _validate_ids(query_ids, "query_ids")
    r_ids = _validate_ids(reference_ids, "reference_ids")
    matrix = _validate_matrix(scores, q_ids, r_ids)
    with target.open("wb") as handle:
        np.savez_compressed(handle, query_ids=q_ids, reference_ids=r_ids, scores=matrix)
    return target


def load_similarity_npz(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """读取并校验标准相似度文件，返回 (query_ids, reference_ids, scores)。"""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(
            f"similarity file not found: {target}; "
            "expected <similarities-dir>/<dataset>.npz"
        )

    try:
        with np.load(target, allow_pickle=False) as data:
            missing = [key for key in SIMILARITY_KEYS if key not in data.files]
            if missing:
                raise ValueError(f"similarity file {target} is missing keys: {missing}")
            query_ids = np.asarray(data["query_ids"]).astype(str)
            reference_ids = np.asarray(data["reference_ids"]).astype(str)
            scores = np.asarray(data["scores"], dtype=np.float64)
    except OSError as exc:
        raise ValueError(f"cannot read similarity file: {target}") from exc

    q_ids = _validate_ids(query_ids.tolist(), "query_ids")
    r_ids = _validate_ids(reference_ids.tolist(), "reference_ids")
    matrix = _validate_matrix(scores, q_ids, r_ids)
    return q_ids, r_ids, matrix
