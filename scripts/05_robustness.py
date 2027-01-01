"""Step 5: robustness check on the frozen Vistel test split.

Team ``augment.py`` is applied to the *query* images only (the gallery stays
clean).  For each augmentation spec we recompute SIFT / HOG scores against the
unchanged gallery, and report rank-1, auth accuracy under the clean-validation
threshold and mean RANSAC inliers.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np
import pandas as pd

import augment as aug
from fundus_auth.config import FEATURE_DIR, RESULT_DIR, WORK_SIZE, ensure_output_dirs
from fundus_auth.dataset import load_index
from fundus_auth.evaluate import make_view
from fundus_auth.features_global import compute_descriptors_for_record, load_global_features
from fundus_auth.features_keypoint import (
    RATIO_TEST,
    RANSAC_CONFIDENCE,
    RANSAC_MAX_ITERS,
    RANSAC_REPROJ,
    _ransac_inliers,
    extract_keypoints,
    get_keypoints_cached,
)
from fundus_auth.preprocess import preprocess_record
from fundus_auth.splits import get_partition, load_splits

SPEC_NAMES = [
    "identity",
    "rotation_plus_4",
    "rotation_minus_4",
    "scale_096",
    "scale_104",
    "translate_x_plus_15",
    "translate_y_minus_15",
    "brightness_minus_12",
    "brightness_plus_12",
    "contrast_095",
    "blur_08",
    "mild_combined_a",
]
SPECS = {
    name: (aug.AugmentationSpec("identity") if name == "identity" else aug.AUGMENTATION_PLAN_BY_NAME[name])
    for name in SPEC_NAMES
}


def main() -> None:
    ensure_output_dirs()
    dataset = "vistel"
    splits = load_splits()
    index = load_index(dataset)
    queries, gallery = get_partition(dataset, "test", splits)
    main_metrics = pd.read_csv(RESULT_DIR / "metrics_main.csv")
    tau_sift = float(
        main_metrics[(main_metrics.dataset == dataset) & (main_metrics.label == "sift")
                     & (main_metrics.partition == "val")]["tau"].iloc[0]
    )
    tau_hog = float(
        main_metrics[(main_metrics.dataset == dataset) & (main_metrics.label == "hog")
                     & (main_metrics.partition == "val")]["tau"].iloc[0]
    )

    vmap = dict(zip(index["image_id"], index["vessel_path"].fillna("")))
    # clean gallery features
    gal_sift = [get_keypoints_cached(dataset, row, "sift") for _, row in gallery.iterrows()]
    _, gl_features = load_global_features(dataset)
    gal_hog = gl_features["hog"]
    gal_ids = list(load_global_features(dataset)[0])
    pos = {str(i): k for k, i in enumerate(gal_ids)}
    gal_hog = np.stack([gal_hog[pos[str(i)]] for i in gallery["image_id"]])
    gal_hog /= np.linalg.norm(gal_hog, axis=1, keepdims=True) + 1e-9

    rows = []
    started = time.time()
    for spec_name in SPEC_NAMES:
        spec = SPECS[spec_name]
        inliers = np.zeros((len(queries), len(gallery)), np.int32)
        good = np.zeros((len(queries), len(gallery)), np.int32)
        hog = np.zeros((len(queries), len(gallery)), np.float32)
        # 1) extract augmented query features once per spec
        q_feats = []
        for _, row in queries.iterrows():
            rec = preprocess_record(
                row["path"], dataset, image_id=row["image_id"], target=WORK_SIZE,
                vessel_path=vmap.get(row["image_id"]) or None,
            )
            rec_a = aug.apply_augmentation(rec, spec)
            xq = np.ascontiguousarray(rec_a["enhanced"])
            if xq.dtype != np.uint8:
                xq = np.clip(xq, 0, 255).astype(np.uint8)
            pts_q, desc_q = extract_keypoints({"enhanced": xq}, "sift")
            hog_q = compute_descriptors_for_record(rec_a)["hog"]
            q_feats.append((pts_q, desc_q, gal_hog @ (hog_q / (np.linalg.norm(hog_q) + 1e-9))))
        # 2) match augmented queries against the clean gallery (one FLANN index per gallery image)
        for j, (pts_g, desc_g) in enumerate(gal_sift):
            if len(desc_g) < 2:
                continue
            flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=32))
            flann.add([desc_g]); flann.train()
            for i, (pts_q, desc_q, hog_scores) in enumerate(q_feats):
                hog[i] = hog_scores
                if len(desc_q) < 2:
                    continue
                pairs = flann.knnMatch(desc_q, k=2)
                qi, ti = [], []
                for pair in pairs:
                    if len(pair) < 2:
                        continue
                    a, b = pair
                    if a.distance < RATIO_TEST * b.distance:
                        qi.append(a.queryIdx); ti.append(a.trainIdx)
                good[i, j] = len(qi)
                if len(qi) >= 4:
                    inliers[i, j] = _ransac_inliers(
                        pts_q[np.asarray(qi)], pts_g[np.asarray(ti)], np.arange(len(qi))
                    )
        print(f"[robust/{spec_name}] done in {time.time() - started:.1f}s", flush=True)

        q_eye = queries["eye_id"].to_numpy(dtype=object)
        g_eye = gallery["eye_id"].to_numpy(dtype=object)
        view_s = make_view(inliers, q_eye, g_eye)
        at_s = view_s.at_threshold(tau_sift)
        view_h = make_view(hog, q_eye, g_eye)
        at_h = view_h.at_threshold(tau_hog)
        rows.append({
            "spec": spec_name,
            "rotation_deg": spec.rotation_deg, "scale": spec.scale,
            "tx": spec.translate_x_px, "ty": spec.translate_y_px,
            "brightness": spec.brightness_delta, "contrast": spec.contrast_factor,
            "blur": spec.blur_sigma,
            "sift_rank1": float(view_s.rank1.mean()),
            "sift_auth_acc": at_s["auth_acc"],
            "sift_accepted": at_s["accepted_rate"],
            "sift_mean_inliers_genuine": float(view_s.genuine.mean()),
            "sift_mean_inliers_impostor": float(view_s.impostor.mean()),
            "sift_genuine_top1": float(view_s.top1_score.mean()),
            "hog_rank1": float(view_h.rank1.mean()),
            "hog_auth_acc": at_h["auth_acc"],
            "hog_accepted": at_h["accepted_rate"],
            "hog_genuine_top1": float(view_h.top1_score.mean()),
            "hog_impostor_max": float(view_h.impostor.max()),
        })
        print(spec_name, rows[-1], flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(RESULT_DIR / "robustness_vistel_test.csv", index=False, encoding="utf-8-sig")
    print(out[["spec", "sift_rank1", "sift_auth_acc", "sift_mean_inliers_genuine", "hog_rank1", "hog_auth_acc"]].to_string(index=False))


if __name__ == "__main__":
    main()
