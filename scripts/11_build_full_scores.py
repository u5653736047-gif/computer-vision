"""Step 11: full query x gallery keypoint score matrices (all eyes, both roles).

The frozen split only stores the query x gallery blocks of the two partitions
(val and test).  To study how much the reported numbers depend on the *single*
frozen split (repeated random eye-level cross-validation, step 12), we need
the score of every test-role image against every reference-role image.

Build strategy
--------------
Re-use the two existing partition matrices and only compute the missing
cross blocks (val queries x test gallery, test queries x val gallery), which
halves the amount of matching.  The resulting matrix is saved as

    outputs/scores/{dataset}__keypoint__{method}__full.npz

with keys query_ids / gallery_ids / query_eye / gallery_eye / good / inliers.
The ordering is image_id sorted, exactly like the global-feature matrices, so
that step 12 can apply the same random splits to every method.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from fundus_auth.config import SCORE_DIR, ensure_output_dirs
from fundus_auth.dataset import load_index
from fundus_auth.features_deep import (
    _ransac_inliers_similarity,
    get_xfeat_cached,
    mnn_match,
)
from fundus_auth.features_keypoint import (
    _ransac_inliers,
    get_keypoints_cached,
    match_pair,
    score_path,
)

KEYPOINT_METHODS = ["sift", "xfeat", "sift_l2", "orb"]
DATASETS = ["fire", "vistel"]


def full_path(dataset: str, method: str) -> Path:
    return SCORE_DIR / f"{dataset}__keypoint__{method}__full.npz"


def build_full(dataset: str, method: str, force: bool = False) -> Path | None:
    target = full_path(dataset, method)
    if target.exists() and not force:
        print(f"skip existing {target.name}", flush=True)
        return target

    index = load_index(dataset)
    queries = index[index["role"] == "test"].sort_values("image_id").reset_index(drop=True)
    gallery = index[index["role"] == "reference"].sort_values("image_id").reset_index(drop=True)
    n_q, n_g = len(queries), len(gallery)
    q_pos = {iid: pos for pos, iid in enumerate(queries["image_id"])}
    g_pos = {iid: pos for pos, iid in enumerate(gallery["image_id"])}

    good = np.zeros((n_q, n_g), np.int32)
    inliers = np.zeros((n_q, n_g), np.int32)
    filled = np.zeros((n_q, n_g), bool)

    # Re-use the frozen partition blocks that were already computed.
    for partition in ("val", "test"):
        source = score_path(dataset, method, partition)
        if not source.exists():
            continue
        data = np.load(source, allow_pickle=True)
        q_ids = [str(x) for x in data["query_ids"]]
        g_ids = [str(x) for x in data["gallery_ids"]]
        rows = np.array([q_pos[q] for q in q_ids])
        cols = np.array([g_pos[g] for g in g_ids])
        good[np.ix_(rows, cols)] = data["good"]
        inliers[np.ix_(rows, cols)] = data["inliers"]
        filled[np.ix_(rows, cols)] = True

    missing = int((~filled).sum())
    total = n_q * n_g
    print(
        f"[{dataset}/{method}] full matrix {n_q}x{n_g}={total} pairs, "
        f"reuse {total - missing}, compute {missing}",
        flush=True,
    )

    if missing:
        is_deep = method == "xfeat"
        is_float = method.startswith("sift")
        if is_deep:
            q_feats = [get_xfeat_cached(dataset, row) for _, row in queries.iterrows()]
            g_feats = [get_xfeat_cached(dataset, row) for _, row in gallery.iterrows()]
        else:
            q_feats = [get_keypoints_cached(dataset, row, method) for _, row in queries.iterrows()]
            g_feats = [get_keypoints_cached(dataset, row, method) for _, row in gallery.iterrows()]

        started = time.time()
        done = 0
        for j in range(n_g):
            rows = np.flatnonzero(~filled[:, j])
            if rows.size == 0:
                continue
            points_g, desc_g = g_feats[j]
            if is_deep:
                if len(desc_g) < 2:
                    done += rows.size
                    continue
                for i in rows:
                    points_q, desc_q = q_feats[i]
                    if len(desc_q) < 2:
                        continue
                    q_idx, g_idx = mnn_match(desc_q, desc_g)
                    good[i, j] = len(q_idx)
                    if len(q_idx) >= 4:
                        inliers[i, j] = _ransac_inliers_similarity(
                            points_q[q_idx], points_g[g_idx]
                        )
            else:
                flann = None
                bf = None
                if is_float:
                    if len(desc_g) >= 2:
                        flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=32))
                        flann.add([desc_g])
                        flann.train()
                else:
                    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
                for i in rows:
                    points_q, desc_q = q_feats[i]
                    n_good, n_inl = match_pair(
                        points_q,
                        desc_q,
                        points_g,
                        desc_g,
                        method=method,
                        flann_index=flann,
                        bf_matcher=bf,
                    )
                    good[i, j] = n_good
                    inliers[i, j] = n_inl
            done += rows.size
            if (j + 1) % 10 == 0 or j == n_g - 1:
                elapsed = time.time() - started
                rate = done / max(elapsed, 1e-6)
                print(
                    f"[{dataset}/{method}] gallery {j + 1}/{n_g} | missing {done}/{missing} "
                    f"| {elapsed:.1f}s | {rate:.1f} pairs/s",
                    flush=True,
                )
    else:
        print(f"[{dataset}/{method}] nothing missing, saving.", flush=True)

    payload = {
        "query_ids": queries["image_id"].to_numpy(dtype=object),
        "gallery_ids": gallery["image_id"].to_numpy(dtype=object),
        "query_eye": queries["eye_id"].to_numpy(dtype=object),
        "gallery_eye": gallery["eye_id"].to_numpy(dtype=object),
        "good": good,
        "inliers": inliers,
        "query_path": queries["path"].to_numpy(dtype=object),
        "gallery_path": gallery["path"].to_numpy(dtype=object),
    }
    ensure_output_dirs()
    np.savez_compressed(target, **payload)
    print(f"saved {target.name}", flush=True)
    return target


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", nargs="+", default=DATASETS, choices=DATASETS)
    parser.add_argument("--method", nargs="+", default=KEYPOINT_METHODS, choices=KEYPOINT_METHODS)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    for dataset in args.dataset:
        for method in args.method:
            build_full(dataset, method, force=args.force)


if __name__ == "__main__":
    main()
