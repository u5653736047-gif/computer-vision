"""Deep keypoint slot on the team's shared preprocessing pipeline.

Same protocol as the in-house keypoint slot (``features_keypoint.py`` /
``features_deep.py``): detect + describe on the preprocessed image, mutual
nearest neighbour matching for XFeat (Lowe ratio 0.75 for SIFT), RANSAC
similarity transform, inlier count = similarity score.  Only the *input
pipeline* changes: images come from the team's ``preprocess/`` products via
``preprocess_team.load_team_record`` (FOV mask, FOV-bbox crop, CLAHE, either
long side 1024 or a square 640 DL cache).

Features and score matrices are cached separately from the in-house ones so
that both can be compared side by side:

    outputs/features/keypoint_team/<variant>/<dataset>/<id>__<method>.npz
    outputs/scores/{dataset}__team__{variant}__{method}__{partition}.npz
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from .config import FEATURE_DIR, RATIO_TEST, SCORE_DIR, ensure_output_dirs
from .features_deep import _ransac_inliers_similarity, extract_xfeat, mnn_match
from .features_keypoint import _ransac_inliers, extract_keypoints, match_pair
from .preprocess_team import TEAM_VARIANTS, load_team_record

TEAM_FEATURE_DIR = FEATURE_DIR / "keypoint_team"


def team_feature_path(variant: str, dataset: str, image_id: str, method: str) -> Path:
    safe = str(image_id).replace(":", "__")
    return TEAM_FEATURE_DIR / variant / dataset / f"{safe}__{method}.npz"


def team_score_path(dataset: str, variant: str, method: str, partition: str) -> Path:
    return SCORE_DIR / f"{dataset}__team__{variant}__{method}__{partition}.npz"


def extract_team_feature(record: dict[str, Any], method: str) -> tuple[np.ndarray, np.ndarray]:
    """Extract keypoints/descriptors from a team-preprocessed record."""
    method = method.lower()
    if method == "xfeat":
        return extract_xfeat(record)
    return extract_keypoints(record, method)


def get_team_feature_cached(
    variant: str, dataset: str, row: pd.Series | dict[str, Any], method: str
) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(row, dict):
        row = pd.Series(row)
    path = team_feature_path(variant, dataset, row["image_id"], method)
    is_float = method != "orb"
    if path.exists():
        data = np.load(path)
        points = data["points"].astype(np.float32)
        desc = data["descriptors"].astype(np.float32) if is_float else data["descriptors"].astype(np.uint8)
        return points, desc
    record = load_team_record(variant, dataset, row["image_id"], row["role"])
    points, desc = extract_team_feature(record, method)
    path.parent.mkdir(parents=True, exist_ok=True)
    if is_float:
        np.savez_compressed(path, points=points.astype(np.float16), descriptors=desc.astype(np.float16))
    else:
        np.savez_compressed(path, points=points, descriptors=desc)
    return points, desc


def ensure_team_features(
    variant: str,
    dataset: str,
    queries: pd.DataFrame,
    gallery: pd.DataFrame,
    method: str,
) -> None:
    """Extract and cache every feature needed for one variant (progress printed)."""
    ensure_output_dirs()
    started = time.time()
    rows = list(queries.to_dict("records")) + list(gallery.to_dict("records"))
    for i, row in enumerate(rows, start=1):
        get_team_feature_cached(variant, dataset, row, method)
        if i % 25 == 0 or i == len(rows):
            print(
                f"[{dataset}/{variant}/{method}] features {i}/{len(rows)} in {time.time() - started:.1f}s",
                flush=True,
            )


def _score_column(
    points_g: np.ndarray,
    desc_g: np.ndarray,
    q_feats: list[tuple[np.ndarray, np.ndarray]],
    method: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Score every query against one gallery image -> (good, inliers) vectors."""
    n_q = len(q_feats)
    good = np.zeros(n_q, np.int32)
    inliers = np.zeros(n_q, np.int32)
    if len(desc_g) < 2:
        return good, inliers
    if method == "xfeat":
        for i, (points_q, desc_q) in enumerate(q_feats):
            if len(desc_q) < 2:
                continue
            q_idx, g_idx = mnn_match(desc_q, desc_g)
            good[i] = len(q_idx)
            if len(q_idx) >= 4:
                inliers[i] = _ransac_inliers_similarity(points_q[q_idx], points_g[g_idx])
        return good, inliers

    is_float = method.startswith("sift")
    flann = None
    bf = None
    if is_float:
        flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=32))
        flann.add([desc_g])
        flann.train()
    else:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    for i, (points_q, desc_q) in enumerate(q_feats):
        if desc_q is None or len(desc_q) < 2:
            continue
        n_good, n_inl = match_pair(
            points_q, desc_q, points_g, desc_g, method=method, flann_index=flann, bf_matcher=bf
        )
        good[i] = n_good
        inliers[i] = n_inl
    return good, inliers


def _make_worker_state(q_rows: list[dict], g_rows: list[dict], variant: str, dataset: str, method: str):
    q_feats = [get_team_feature_cached(variant, dataset, row, method) for row in q_rows]
    g_feats = [get_team_feature_cached(variant, dataset, row, method) for row in g_rows]
    return q_feats, g_feats


_WORKER: dict[str, Any] = {}


def _init_worker(q_rows: list[dict], g_rows: list[dict], variant: str, dataset: str, method: str) -> None:
    q_feats, g_feats = _make_worker_state(q_rows, g_rows, variant, dataset, method)
    _WORKER.update(q_feats=q_feats, g_feats=g_feats, method=method)


def _worker_column(j: int) -> tuple[int, np.ndarray, np.ndarray]:
    points_g, desc_g = _WORKER["g_feats"][j]
    good, inliers = _score_column(points_g, desc_g, _WORKER["q_feats"], _WORKER["method"])
    return j, good, inliers


def compute_pairwise_scores_team(
    dataset: str,
    variant: str,
    method: str,
    queries: pd.DataFrame,
    gallery: pd.DataFrame,
    jobs: int = 1,
) -> dict[str, np.ndarray]:
    """Compute the query x gallery (good, inliers) matrices on a team variant."""
    if variant not in TEAM_VARIANTS:
        raise ValueError(f"unknown team variant: {variant!r}")
    ensure_output_dirs()
    ensure_team_features(variant, dataset, queries, gallery, method)
    q_rows = queries.to_dict("records")
    g_rows = gallery.to_dict("records")
    n_q, n_g = len(q_rows), len(g_rows)
    good = np.zeros((n_q, n_g), np.int32)
    inliers = np.zeros((n_q, n_g), np.int32)

    started = time.time()
    if jobs and jobs > 1 and n_g > 1:
        with ProcessPoolExecutor(
            max_workers=int(jobs),
            initializer=_init_worker,
            initargs=(q_rows, g_rows, variant, dataset, method),
        ) as pool:
            for done, (j, good_col, inl_col) in enumerate(pool.map(_worker_column, range(n_g)), start=1):
                good[:, j] = good_col
                inliers[:, j] = inl_col
                if done % 10 == 0 or done == n_g:
                    elapsed = time.time() - started
                    print(
                        f"[{dataset}/{variant}/{method}] gallery {done}/{n_g} | {elapsed:.1f}s "
                        f"| {done * n_q / max(elapsed, 1e-6):.1f} pairs/s",
                        flush=True,
                    )
    else:
        q_feats, g_feats = _make_worker_state(q_rows, g_rows, variant, dataset, method)
        for j in range(n_g):
            points_g, desc_g = g_feats[j]
            good[:, j], inliers[:, j] = _score_column(points_g, desc_g, q_feats, method)
            if (j + 1) % 10 == 0 or j == n_g - 1:
                elapsed = time.time() - started
                print(
                    f"[{dataset}/{variant}/{method}] gallery {j + 1}/{n_g} | {elapsed:.1f}s "
                    f"| {(j + 1) * n_q / max(elapsed, 1e-6):.1f} pairs/s",
                    flush=True,
                )

    q_feats_kp = [len(get_team_feature_cached(variant, dataset, row, method)[0]) for row in q_rows]
    g_feats_kp = [len(get_team_feature_cached(variant, dataset, row, method)[0]) for row in g_rows]
    return {
        "query_ids": queries["image_id"].to_numpy(dtype=object),
        "gallery_ids": gallery["image_id"].to_numpy(dtype=object),
        "query_eye": queries["eye_id"].to_numpy(dtype=object),
        "gallery_eye": gallery["eye_id"].to_numpy(dtype=object),
        "query_path": queries["path"].to_numpy(dtype=object),
        "gallery_path": gallery["path"].to_numpy(dtype=object),
        "good": good,
        "inliers": inliers,
        "kp_q": np.asarray(q_feats_kp, np.int32),
        "kp_g": np.asarray(g_feats_kp, np.int32),
        "variant": np.asarray([variant]),
        "method": np.asarray([method]),
    }


def save_team_scores(
    dataset: str, variant: str, method: str, partition: str, payload: dict[str, np.ndarray]
) -> Path:
    path = team_score_path(dataset, variant, method, partition)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)
    return path


def load_team_scores(dataset: str, variant: str, method: str, partition: str) -> dict[str, np.ndarray]:
    path = team_score_path(dataset, variant, method, partition)
    with np.load(path, allow_pickle=True) as data:
        return {k: data[k] for k in data.files}
