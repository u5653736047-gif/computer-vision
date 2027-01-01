"""RootSIFT 描述子匹配与几何校验打分。

匹配流程：余弦相似度 Top-2 + Lowe ratio test + 互为最近邻，
再用 RANSAC 拟合相似变换（旋转、等比缩放、平移）统计内点数。
分数定义：score_raw = 内点数；score_norm = 内点数 / min(两张图关键点数)。
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class MatchConfig:
    """一对图片的描述子匹配参数。"""

    ratio: float = 0.8
    min_sim: float = 0.0
    mutual: bool = True
    max_matches: int = 500
    min_matches: int = 8
    reproj: float = 4.0
    max_iters: int = 2000

    def __post_init__(self) -> None:
        if not 0.0 < float(self.ratio) < 1.0:
            raise ValueError(f"ratio must be in (0, 1), got {self.ratio!r}")
        if int(self.max_matches) <= 0:
            raise ValueError(f"max_matches must be positive, got {self.max_matches!r}")
        if int(self.min_matches) <= 0:
            raise ValueError(f"min_matches must be positive, got {self.min_matches!r}")
        if float(self.reproj) <= 0.0:
            raise ValueError(f"reproj must be positive, got {self.reproj!r}")
        if int(self.max_iters) <= 0:
            raise ValueError(f"max_iters must be positive, got {self.max_iters!r}")


DEFAULT_MATCH_CONFIG = MatchConfig()


def match_descriptors(
    q_desc: np.ndarray,
    r_desc: np.ndarray,
    q_pts: np.ndarray,
    r_pts: np.ndarray,
    config: MatchConfig = DEFAULT_MATCH_CONFIG,
) -> dict[str, int]:
    """对一对图片做描述子匹配 + RANSAC 相似变换校验，返回匹配数与内点数。"""
    nq, nr = len(q_desc), len(r_desc)
    zero = {"n_matches": 0, "n_inliers": 0}
    if nq < max(1, config.min_matches) or nr < max(2, config.min_matches):
        return zero

    # RootSIFT 向量已 L2 归一化，内积即余弦相似度
    similarity = q_desc @ r_desc.T
    part = np.argpartition(-similarity, 1, axis=1)[:, :2]
    values = np.take_along_axis(similarity, part, axis=1)
    order = np.argsort(-values, axis=1)
    top_idx = np.take_along_axis(part, order, axis=1)
    top_val = np.take_along_axis(values, order, axis=1)
    best_r = top_idx[:, 0]
    s1 = top_val[:, 0]
    s2 = top_val[:, 1]

    # Lowe ratio test 在距离等价于余弦下的形式：s1 > 1 - r^2 + r^2 * s2
    ratio_sq = config.ratio * config.ratio
    keep = (s1 > 1.0 - ratio_sq + ratio_sq * s2) & (s1 >= config.min_sim)
    if config.mutual:
        back = np.argmax(similarity, axis=0)
        keep &= back[best_r] == np.arange(nq)
    qi = np.nonzero(keep)[0]
    if len(qi) == 0:
        return zero

    ri = best_r[qi]
    sims = s1[qi]
    if len(qi) > config.max_matches:
        selection = np.argsort(-sims)[: config.max_matches]
        qi, ri = qi[selection], ri[selection]

    n_matches = int(len(qi))
    n_inliers = 0
    if n_matches >= config.min_matches:
        src = r_pts[ri, :2].astype(np.float32)
        dst = q_pts[qi, :2].astype(np.float32)
        matrix, inliers = cv2.estimateAffinePartial2D(
            src,
            dst,
            method=cv2.RANSAC,
            ransacReprojThreshold=float(config.reproj),
            maxIters=int(config.max_iters),
            confidence=0.995,
            refineIters=10,
        )
        if matrix is not None and inliers is not None:
            n_inliers = int(inliers.sum())
    return {"n_matches": n_matches, "n_inliers": n_inliers}


def score_pair(
    q_desc: np.ndarray,
    r_desc: np.ndarray,
    q_pts: np.ndarray,
    r_pts: np.ndarray,
    config: MatchConfig = DEFAULT_MATCH_CONFIG,
) -> dict[str, float]:
    """返回一对图片的匹配统计与两个打分（score_raw / score_norm）。"""
    stats = match_descriptors(q_desc, r_desc, q_pts, r_pts, config)
    n_matches = int(stats["n_matches"])
    n_inliers = int(stats["n_inliers"])
    denom = min(len(q_pts), len(r_pts))
    return {
        "n_matches": float(n_matches),
        "n_inliers": float(n_inliers),
        "inlier_ratio": round(n_inliers / n_matches, 4) if n_matches else 0.0,
        "score_raw": float(n_inliers),
        "score_norm": round(n_inliers / denom, 5) if denom else 0.0,
    }
