"""Step 10: robustness check of the deep keypoint slot (XFeat) on Vistel test.

Same protocol as step 5: team ``augment.py`` is applied to the *query* images
only, the gallery stays clean, and the threshold is the one frozen from the
clean validation split (tau_xfeat).  Matches = mutual nearest neighbours,
score = RANSAC similarity inliers.

Writes outputs/results/robustness_xfeat_vistel_test.csv (one row per spec,
same spec metadata columns as robustness_vistel_test.csv so the figure script
can merge the two tables).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

import augment as aug
from fundus_auth.config import RESULT_DIR, WORK_SIZE, ensure_output_dirs
from fundus_auth.dataset import load_index
from fundus_auth.evaluate import make_view
from fundus_auth.features_deep import extract_xfeat, get_xfeat_cached, mnn_match
from fundus_auth.features_keypoint import _ransac_inliers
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
    queries, gallery = get_partition(dataset, "test", splits)
    main_metrics = pd.read_csv(RESULT_DIR / "metrics_main.csv")
    tau = float(
        main_metrics[(main_metrics.dataset == dataset) & (main_metrics.label == "xfeat")
                     & (main_metrics.partition == "val")]["tau"].iloc[0]
    )
    print(f"frozen tau_xfeat = {tau}", flush=True)

    gal_feats = [get_xfeat_cached(dataset, row) for _, row in gallery.iterrows()]
    records = []
    for _, row in queries.iterrows():
        rec = preprocess_record(row["path"], dataset, image_id=row["image_id"], target=WORK_SIZE)
        records.append(rec)

    rows = []
    for spec_name in SPEC_NAMES:
        spec = SPECS[spec_name]
        started = time.time()
        inliers = np.zeros((len(queries), len(gallery)), np.int32)
        good = np.zeros((len(queries), len(gallery)), np.int32)
        q_feats = []
        for rec in records:
            rec_a = aug.apply_augmentation(rec, spec)
            xq = np.ascontiguousarray(rec_a["enhanced"])
            if xq.dtype != np.uint8:
                xq = np.clip(xq, 0, 255).astype(np.uint8)
            fov = rec_a.get("fov_mask", rec["fov_mask"])
            q_feats.append(extract_xfeat({"enhanced": xq, "fov_mask": fov}))
        for j, (points_g, desc_g) in enumerate(gal_feats):
            for i, (points_q, desc_q) in enumerate(q_feats):
                if len(desc_q) < 2 or len(desc_g) < 2:
                    continue
                qi, gi = mnn_match(desc_q, desc_g)
                good[i, j] = len(qi)
                if len(qi) >= 4:
                    inliers[i, j] = _ransac_inliers(points_q[qi], points_g[gi], np.arange(len(qi)))
        print(f"[robust/xfeat/{spec_name}] done in {time.time() - started:.1f}s", flush=True)

        q_eye = queries["eye_id"].to_numpy(dtype=object)
        g_eye = gallery["eye_id"].to_numpy(dtype=object)
        view = make_view(inliers, q_eye, g_eye)
        at = view.at_threshold(tau)
        rows.append({
            "spec": spec_name,
            "rotation_deg": spec.rotation_deg, "scale": spec.scale,
            "tx": spec.translate_x_px, "ty": spec.translate_y_px,
            "brightness": spec.brightness_delta, "contrast": spec.contrast_factor,
            "blur": spec.blur_sigma,
            "rank1": float(view.rank1.mean()),
            "auth_acc": at["auth_acc"],
            "accepted": at["accepted_rate"],
            "mean_inliers_genuine": float(view.genuine.mean()),
            "mean_inliers_impostor": float(view.impostor.mean()),
            "genuine_min": float(view.genuine.min()),
            "impostor_max": float(view.impostor.max()),
            "genuine_top1": float(view.top1_score.mean()),
        })

    out = pd.DataFrame(rows)
    out.to_csv(RESULT_DIR / "robustness_xfeat_vistel_test.csv", index=False, encoding="utf-8-sig")
    print(out[["spec", "rank1", "auth_acc", "mean_inliers_genuine", "impostor_max"]].to_string(index=False))


if __name__ == "__main__":
    main()
