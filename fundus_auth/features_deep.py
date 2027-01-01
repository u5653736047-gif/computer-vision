"""Deep keypoint slot: XFeat (CVPR 2024) via OpenCV's ONNX detector.

XFeat = lightweight CNN keypoint detector + 64-d descriptor.  We use the
ONNX export that ships with OpenCV's test data and run it through
``cv2.XFeat_createFromMemory`` (the path contains non-ASCII characters, so the
model is read into memory instead of passing a file path).

Protocol (kept identical to the hand-crafted keypoint slot):
  1. detect + describe on the same 768x768 CLAHE-green image, FOV mask applied,
     at most 3000 keypoints (same budget as SIFT nfeatures);
  2. match with mutual nearest neighbour on cosine similarity (XFeat descriptors
     are L2-normalised).  A Lowe ratio test is *not* used: with 64-d learned
     descriptors the second neighbour is often a near-duplicate cell and the
     ratio filter removes almost all true matches (FIRE P23 pair: 0 vs 133
     inliers with MNN, see report);
  3. geometric verification: RANSAC similarity transform (4 px, 2000 iters),
     inlier count = similarity score.

The keypoint budget is the only tuned parameter; threshold tau is still tuned
on the validation split by the shared evaluation script.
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
    SCORE_DIR,
    WORK_SIZE,
    XFEAT_INPUT_SIZE,
    XFEAT_MAX_KEYPOINTS,
    XFEAT_MODEL,
    XFEAT_SCORE_THRESHOLD,
    ensure_output_dirs,
)
from .features_keypoint import _ransac_inliers
from .preprocess import preprocess_record

KPT_CACHE = FEATURE_DIR / "keypoint"
XFEAT_DIM = 64

_DETECTOR = None


def _cache_path(dataset: str, image_id: str) -> Path:
    safe = image_id.replace(":", "__")
    return KPT_CACHE / dataset / f"{safe}__xfeat.npz"


def _load_detector():
    """Create the XFeat detector once per process from the ONNX bytes."""
    global _DETECTOR
    if _DETECTOR is None:
        if not XFEAT_MODEL.exists():
            raise FileNotFoundError(
                f"missing XFeat ONNX weights: {XFEAT_MODEL}. "
                "Download models/xfeat.onnx from opencv_extra (see models/README.md)."
            )
        buffer = np.fromfile(str(XFEAT_MODEL), dtype=np.uint8)
        _DETECTOR = cv2.XFeat_createFromMemory(
            buffer,
            int(XFEAT_MAX_KEYPOINTS),
            float(XFEAT_SCORE_THRESHOLD),
            (int(XFEAT_INPUT_SIZE), int(XFEAT_INPUT_SIZE)),
        )
    return _DETECTOR


def extract_xfeat(record: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return (keypoints Nx2 float32, L2-normalised descriptors Nx64 float32)."""
    image = np.ascontiguousarray(record["enhanced"])
    mask = record.get("fov_mask")
    if mask is not None:
        mask = np.ascontiguousarray(mask, dtype=np.uint8)
    detector = _load_detector()
    keypoints, descriptors = detector.detectAndCompute(image, mask)
    if descriptors is None or len(keypoints) == 0:
        return np.zeros((0, 2), np.float32), np.zeros((0, XFEAT_DIM), np.float32)
    points = np.array([kp.pt for kp in keypoints], dtype=np.float32)
    desc = descriptors.astype(np.float32)
    desc /= np.linalg.norm(desc, axis=1, keepdims=True) + 1e-9
    return points, desc


def get_xfeat_cached(dataset: str, row: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    path = _cache_path(dataset, row["image_id"])
    if path.exists():
        data = np.load(path)
        return data["points"].astype(np.float32), data["descriptors"].astype(np.float32)
    record = preprocess_record(
        row["path"], dataset, image_id=row["image_id"], target=WORK_SIZE
    )
    points, desc = extract_xfeat(record)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, points=points.astype(np.float16), descriptors=desc.astype(np.float16))
    return points, desc


def extract_all_xfeat(dataset: str, index: pd.DataFrame) -> None:
    ensure_output_dirs()
    started = time.time()
    rows = index.to_dict("records")
    for i, row in enumerate(rows, start=1):
        get_xfeat_cached(dataset, pd.Series(row))
        if i % 25 == 0 or i == len(rows):
            print(f"[{dataset}/xfeat] extracted {i}/{len(rows)} in {time.time() - started:.1f}s", flush=True)


def mnn_match(desc_q: np.ndarray, desc_g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mutual nearest neighbour matching on cosine similarity.

    Both descriptor sets are L2-normalised, so the dot product is the cosine
    similarity.  Returns aligned index arrays (query_idx, gallery_idx).
    """
    if len(desc_q) == 0 or len(desc_g) == 0:
        empty = np.zeros(0, np.int64)
        return empty, empty
    sim = desc_q @ desc_g.T  # (Nq, Ng) float32
    q_best = np.argmax(sim, axis=1)          # best gallery for every query
    g_best = np.argmax(sim, axis=0)          # best query for every gallery
    query_idx = np.flatnonzero(g_best[q_best] == np.arange(len(desc_q)))
    return query_idx, q_best[query_idx]


def match_pair_xfeat(
    points_q: np.ndarray,
    desc_q: np.ndarray,
    points_g: np.ndarray,
    desc_g: np.ndarray,
) -> tuple[int, int]:
    """Return (mutual matches, RANSAC inliers) for one pair."""
    if len(desc_q) < 2 or len(desc_g) < 2:
        return 0, 0
    query_idx, gallery_idx = mnn_match(desc_q, desc_g)
    if len(query_idx) < 4:
        return int(len(query_idx)), 0
    inliers = _ransac_inliers(points_q[query_idx], points_g[gallery_idx], np.arange(len(query_idx)))
    return int(len(query_idx)), int(inliers)


def _ransac_inliers_similarity(points_q: np.ndarray, points_g: np.ndarray) -> int:
    """Similarity-transform RANSAC on already matched point pairs."""
    return _ransac_inliers(points_q, points_g, np.arange(len(points_q)))


def compute_pairwise_scores_xfeat(
    dataset: str,
    queries: pd.DataFrame,
    gallery: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """Compute the query x gallery matrices (mutual matches, RANSAC inliers)."""
    ensure_output_dirs()
    q_feats = [get_xfeat_cached(dataset, row) for _, row in queries.iterrows()]
    g_feats = [get_xfeat_cached(dataset, row) for _, row in gallery.iterrows()]
    n_q, n_g = len(q_feats), len(g_feats)
    good = np.zeros((n_q, n_g), np.int32)
    inliers = np.zeros((n_q, n_g), np.int32)
    kp_q = np.array([len(p[0]) for p in q_feats], np.int32)
    kp_g = np.array([len(p[0]) for p in g_feats], np.int32)
    started = time.time()
    for j in range(n_g):
        points_g, desc_g = g_feats[j]
        if len(desc_g) < 2:
            continue
        for i in range(n_q):
            points_q, desc_q = q_feats[i]
            if len(desc_q) < 2:
                continue
            query_idx, gallery_idx = mnn_match(desc_q, desc_g)
            good[i, j] = len(query_idx)
            if len(query_idx) >= 4:
                inliers[i, j] = _ransac_inliers_similarity(
                    points_q[query_idx], points_g[gallery_idx]
                )
        if (j + 1) % 20 == 0 or j == n_g - 1:
            print(
                f"[{dataset}/xfeat] gallery {j + 1}/{n_g}, elapsed {time.time() - started:.1f}s",
                flush=True,
            )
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
