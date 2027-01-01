"""Supplementary case-study figures: SIFT inlier matches and Vistel HOG errors.

The SIFT match visualisations load the *cached* float16 keypoints used by the
scoring pipeline (trees=4, checks=32), so the ``good`` / ``inliers`` numbers
printed on the image are identical to the evaluation CSV.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import pandas as pd

from fundus_auth.config import ERROR_DIR, RESULT_DIR, WORK_SIZE, ensure_output_dirs
from fundus_auth.dataset import load_index
from fundus_auth.features_keypoint import get_keypoints_cached
from fundus_auth.io_utils import imread
from fundus_auth.preprocess import preprocess_record


def _match_cached(dataset: str, q_id: str, g_id: str):
    """Replicate match_pair() on the cached keypoints; return arrays and stats."""
    index = load_index(dataset)
    q = index[index.image_id == q_id].iloc[0]
    g = index[index.image_id == g_id].iloc[0]
    pts_q, desc_q = get_keypoints_cached(dataset, q, "sift")
    pts_g, desc_g = get_keypoints_cached(dataset, g, "sift")

    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=32))
    flann.add([desc_g])
    flann.train()
    pairs = flann.knnMatch(desc_q, k=2)
    query_idx, train_idx = [], []
    for pair in pairs:
        if len(pair) < 2:
            continue
        first, second = pair
        if first.distance < 0.75 * second.distance:
            query_idx.append(first.queryIdx)
            train_idx.append(first.trainIdx)

    src = pts_q[np.asarray(query_idx, dtype=np.int32)].reshape(-1, 1, 2)
    dst = pts_g[np.asarray(train_idx, dtype=np.int32)].reshape(-1, 1, 2)
    matrix, mask = cv2.estimateAffinePartial2D(
        src.astype(np.float32), dst.astype(np.float32), method=cv2.RANSAC,
        ransacReprojThreshold=4.0, maxIters=2000, confidence=0.995,
    )
    inl = int(mask.sum()) if mask is not None else 0
    angle = float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0]))) if matrix is not None else float("nan")
    scale = float(np.hypot(matrix[0, 0], matrix[1, 0])) if matrix is not None else float("nan")
    return q, g, pts_q, pts_g, query_idx, train_idx, mask, len(query_idx), inl, angle, scale


def draw_sift_matches(dataset: str, q_id: str, g_id: str, out_path: Path, title: str) -> dict:
    q, g, pts_q, pts_g, query_idx, train_idx, mask, n_good, inl, angle, scale = _match_cached(dataset, q_id, g_id)

    kp_q = [cv2.KeyPoint(float(x), float(y), 6) for x, y in pts_q]
    kp_g = [cv2.KeyPoint(float(x), float(y), 6) for x, y in pts_g]
    keep = mask.ravel().astype(bool) if mask is not None else np.zeros(len(query_idx), bool)
    dmatches = [cv2.DMatch(int(i), int(j), 0.0) for i, j, k in zip(query_idx, train_idx, keep) if k]

    rec_q = preprocess_record(q["path"], dataset, image_id=q["image_id"], target=WORK_SIZE)
    rec_g = preprocess_record(g["path"], dataset, image_id=g["image_id"], target=WORK_SIZE)
    img_q = cv2.cvtColor(rec_q["enhanced"], cv2.COLOR_GRAY2BGR)
    img_g = cv2.cvtColor(rec_g["enhanced"], cv2.COLOR_GRAY2BGR)
    vis = cv2.drawMatches(img_q, kp_q, img_g, kp_g, dmatches, None,
                          flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    scale_px = 1400 / vis.shape[1]
    vis = cv2.resize(vis, (1400, int(vis.shape[0] * scale_px)))
    header = np.zeros((44, vis.shape[1], 3), np.uint8)
    cv2.putText(header, f"{title} | kp {len(pts_q)}/{len(pts_g)} | good {n_good} | inliers {inl} | "
                        f"rot {angle:.1f} deg, scale {scale:.2f}", (8, 29),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 1, cv2.LINE_AA)
    vis = np.vstack([header, vis])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".jpg", vis)[1].tofile(str(out_path))
    return {"kp_q": len(pts_q), "kp_g": len(pts_g), "good": n_good, "inliers": inl,
            "angle": angle, "scale": scale}


def main() -> None:
    ensure_output_dirs()
    # 1) SIFT false reject on FIRE val (P23_2)
    pred = pd.read_csv(RESULT_DIR / "predictions_fire_sift_val.csv")
    row = pred[pred.outcome == "false_reject"].iloc[0]
    q_id = row["query_id"]
    g_id = row["true_gallery_id"]
    info = draw_sift_matches("fire", q_id, g_id, ERROR_DIR / "sift_false_reject_fire_P23_2.jpg",
                             "FIRE val false reject: P23_2 vs P23_1")
    print("FIRE false reject:", info)

    # 2) contrast: a successful Vistel pair
    info = draw_sift_matches("vistel", "vistel:vistel0_left_0", "vistel:vistel0_left_1",
                             ERROR_DIR / "sift_success_vistel0_left.jpg",
                             "Vistel success: vistel0_left_0 vs vistel0_left_1")
    print("Vistel success:", info)

    # 3) Vistel HOG errors montage
    pred = pd.read_csv(RESULT_DIR / "predictions_vistel_hog_test.csv")
    errs = pred[pred.outcome != "correct_accept"].head(4)
    size = 280
    strips = []
    for _, r in errs.iterrows():
        panels = []
        for path, tag in ((r["query_path"], "Q"), (r["true_gallery_path"], "true ref"), (r["pred_gallery_path"], "pred ref")):
            im = cv2.resize(imread(path), (size, size), interpolation=cv2.INTER_AREA)
            cv2.putText(im, f"{tag} {Path(path).stem}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
            panels.append(im)
        strip = np.hstack(panels)
        cv2.putText(strip, f"{r['outcome']} genuine={r['genuine_score']:.3f} top1={r['top1_score']:.3f} tau={r['tau']:.3f}",
                    (4, strip.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 0), 1, cv2.LINE_AA)
        strips.append(strip)
    if strips:
        cv2.imencode(".jpg", np.vstack(strips))[1].tofile(str(ERROR_DIR / "errors_vistel_hog_test.jpg"))


if __name__ == "__main__":
    main()
