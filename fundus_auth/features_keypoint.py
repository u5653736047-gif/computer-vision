"""Keypoint slot: SIFT / RootSIFT (main), ORB / AKAZE / BRISK (comparison).

Pipeline for one query-gallery image pair:
  1. detect keypoints + compute descriptors on the 768x768 CLAHE-green image;
  2. kNN descriptor matching (FLANN for SIFT, brute force Hamming for binary
     descriptors) with Lowe's ratio test (0.75);
  3. geometric verification: estimate a similarity transform (rotation +
     uniform scale + translation) with RANSAC (re-projection threshold 4 px)
     and count the inliers.  The inlier count is the similarity score.

Score components (``good`` matches, ``inliers``, keypoint counts) are all
stored so that the final score definition can be chosen on the validation
split only.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .config import (
    FEATURE_DIR,
    RANSAC_CONFIDENCE,
    RANSAC_MAX_ITERS,
    RANSAC_REPROJ,
    RATIO_TEST,
    SCORE_DIR,
    SIFT_CONTRAST,
    SIFT_EDGE,
    SIFT_NFEATURES,
    WORK_SIZE,
    ensure_output_dirs,
)
from .io_utils import imread
from .preprocess import preprocess_record

KPT_CACHE = FEATURE_DIR / "keypoint"
SIFT_DIM = 128


def _cache_path(dataset: str, image_id: str, method: str) -> Path:
    safe = image_id.replace(":", "__")
    return KPT_CACHE / dataset / f"{safe}__{method}.npz"


def _build_detector(method: str):
    method = method.lower()
    if method in ("sift", "sift_l2"):
        return cv2.SIFT_create(
            nfeatures=SIFT_NFEATURES,
            contrastThreshold=SIFT_CONTRAST,
            edgeThreshold=SIFT_EDGE,
        )
    if method == "orb":
        return cv2.ORB_create(nfeatures=SIFT_NFEATURES, fastThreshold=10)
    raise ValueError(f"unknown keypoint method: {method}")


def extract_keypoints(record: dict, method: str = "sift") -> tuple[np.ndarray, np.ndarray]:
    """Return (keypoints Nx2 float32, descriptors) for a preprocessed record."""
    image = record["enhanced"]
    detector = _build_detector(method)
    keypoints, descriptors = detector.detectAndCompute(image, None)
    if descriptors is None or len(keypoints) == 0:
        dim = SIFT_DIM if method.startswith("sift") else 32
        return np.zeros((0, 2), np.float32), np.zeros((0, dim), np.float32 if method.startswith("sift") else np.uint8)
    points = np.array([kp.pt for kp in keypoints], dtype=np.float32)
    if method == "sift_l2":
        # ablation: plain SIFT (L2 normalised), no RootSIFT transform
        return points, descriptors.astype(np.float32)
    if method == "sift":
        # RootSIFT: L1 normalise -> element-wise sqrt -> L2 normalise.
        desc = descriptors.astype(np.float32)
        desc /= desc.sum(axis=1, keepdims=True) + 1e-7
        desc = np.sqrt(desc)
        desc /= np.linalg.norm(desc, axis=1, keepdims=True) + 1e-7
        return points, desc.astype(np.float32)
    return points, descriptors.astype(np.uint8)


def get_keypoints_cached(dataset: str, row: pd.Series, method: str = "sift") -> tuple[np.ndarray, np.ndarray]:
    path = _cache_path(dataset, row["image_id"], method)
    if path.exists():
        data = np.load(path)
        points = data["points"].astype(np.float32)
        desc = data["descriptors"]
        if method.startswith("sift"):
            return points, desc.astype(np.float32)
        return points, desc.astype(np.uint8)
    record = preprocess_record(row["path"], dataset, image_id=row["image_id"], target=WORK_SIZE)
    points, desc = extract_keypoints(record, method)
    path.parent.mkdir(parents=True, exist_ok=True)
    if method.startswith("sift"):
        np.savez_compressed(path, points=points.astype(np.float16), descriptors=desc.astype(np.float16))
    else:
        np.savez_compressed(path, points=points, descriptors=desc)
    return points, desc


def extract_all_keypoints(dataset: str, index: pd.DataFrame, method: str = "sift") -> None:
    ensure_output_dirs()
    started = time.time()
    rows = index.to_dict("records")
    for i, row in enumerate(rows, start=1):
        get_keypoints_cached(dataset, pd.Series(row), method)
        if i % 25 == 0 or i == len(rows):
            print(f"[{dataset}/{method}] extracted {i}/{len(rows)} in {time.time() - started:.1f}s", flush=True)


def _ransac_inliers(points_q: np.ndarray, points_g: np.ndarray, good: np.ndarray) -> int:
    if good.size < 4:
        return 0
    src = points_q[good].reshape(-1, 1, 2).astype(np.float32)
    dst = points_g[good].reshape(-1, 1, 2).astype(np.float32)
    matrix, mask = cv2.estimateAffinePartial2D(
        src,
        dst,
        method=cv2.RANSAC,
        ransacReprojThreshold=RANSAC_REPROJ,
        maxIters=RANSAC_MAX_ITERS,
        confidence=RANSAC_CONFIDENCE,
    )
    if matrix is None or mask is None:
        return 0
    return int(mask.sum())


def match_pair(
    points_q: np.ndarray,
    desc_q: np.ndarray,
    points_g: np.ndarray,
    desc_g: np.ndarray,
    method: str = "sift",
    flann_index=None,
    bf_matcher=None,
) -> tuple[int, int]:
    """Return (good_matches, ransac_inliers) for one pair."""
    if desc_q is None or desc_g is None or len(desc_q) < 2 or len(desc_g) < 2:
        return 0, 0
    if method.startswith("sift"):
        if flann_index is not None:
            matches = flann_index.knnMatch(desc_q, k=2)
        else:
            matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=48))
            matches = matcher.knnMatch(desc_q, desc_g, k=2)
    else:
        if bf_matcher is None:
            bf_matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        matches = bf_matcher.knnMatch(desc_q, desc_g, k=2)
    good_idx = []
    for pair in matches:
        if len(pair) < 2:
            continue
        first, second = pair
        # distance may be 0 for identical descriptors; Lowes ratio still valid
        if first.distance < RATIO_TEST * second.distance:
            good_idx.append(first.queryIdx)
            # store train indices aligned with good_idx via closure below
    if not good_idx:
        return 0, 0
    # Re-run the ratio filter keeping both sides (small overhead, clearer code).
    query_idx, train_idx = [], []
    for pair in matches:
        if len(pair) < 2:
            continue
        first, second = pair
        if first.distance < RATIO_TEST * second.distance:
            query_idx.append(first.queryIdx)
            train_idx.append(first.trainIdx)
    if len(query_idx) < 4:
        return len(query_idx), 0
    points_q_m = points_q[np.asarray(query_idx)]
    points_g_m = points_g[np.asarray(train_idx)]
    inliers = _ransac_inliers(points_q_m, points_g_m, np.arange(len(query_idx)))
    return len(query_idx), inliers


def compute_pairwise_scores(
    dataset: str,
    queries: pd.DataFrame,
    gallery: pd.DataFrame,
    method: str = "sift",
) -> dict[str, np.ndarray]:
    """Compute the full query x gallery score component matrices."""
    ensure_output_dirs()
    q_feats = [get_keypoints_cached(dataset, row, method) for _, row in queries.iterrows()]
    g_feats = [get_keypoints_cached(dataset, row, method) for _, row in gallery.iterrows()]
    n_q, n_g = len(q_feats), len(g_feats)
    good = np.zeros((n_q, n_g), np.int32)
    inliers = np.zeros((n_q, n_g), np.int32)
    kp_q = np.array([len(p[0]) for p in q_feats], np.int32)
    kp_g = np.array([len(p[0]) for p in g_feats], np.int32)

    is_float = method.startswith("sift")
    bf = cv2.BFMatcher(cv2.NORM_HAMMING) if not is_float else None
    flann = None
    started = time.time()
    for j in range(n_g):
        points_g, desc_g = g_feats[j]
        if is_float:
            if desc_g is not None and len(desc_g) >= 2:
                flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=32))
                flann.add([desc_g])
                flann.train()
        for i in range(n_q):
            points_q, desc_q = q_feats[i]
            if is_float:
                if flann is None:
                    continue
                matches = flann.knnMatch(desc_q, k=2)
                pairs = matches
            else:
                pairs = bf.knnMatch(desc_q, desc_g, k=2)
            query_idx, train_idx = [], []
            for pair in pairs:
                if len(pair) < 2:
                    continue
                first, second = pair
                if first.distance < RATIO_TEST * second.distance:
                    query_idx.append(first.queryIdx)
                    train_idx.append(first.trainIdx)
            good[i, j] = len(query_idx)
            if len(query_idx) >= 4:
                inliers[i, j] = _ransac_inliers(
                    points_q[np.asarray(query_idx)],
                    points_g[np.asarray(train_idx)],
                    np.arange(len(query_idx)),
                )
        if (j + 1) % 20 == 0 or j == n_g - 1:
            elapsed = time.time() - started
            print(f"[{dataset}/{method}] gallery {j + 1}/{n_g}, elapsed {elapsed:.1f}s", flush=True)

    return {
        "query_ids": queries["image_id"].to_numpy(dtype=object),
        "gallery_ids": gallery["image_id"].to_numpy(dtype=object),
        "query_eye": queries["eye_id"].to_numpy(dtype=object),
        "gallery_eye": gallery["eye_id"].to_numpy(dtype=object),
        "query_path": queries["path"].to_numpy(dtype=object),
        "gallery_path": gallery["path"].to_numpy(dtype=object),
        "good": good,
        "inliers": inliers,
        "kp_q": kp_q,
        "kp_g": kp_g,
    }


def score_path(dataset: str, method: str, partition: str) -> Path:
    return SCORE_DIR / f"{dataset}__keypoint__{method}__{partition}.npz"


def save_scores(dataset: str, method: str, partition: str, payload: dict[str, np.ndarray]) -> Path:
    path = score_path(dataset, method, partition)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)
    return path


def load_scores(dataset: str, method: str, partition: str) -> dict[str, np.ndarray]:
    path = score_path(dataset, method, partition)
    data = np.load(path, allow_pickle=True)
    return {key: data[key] for key in data.files}
