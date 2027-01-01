"""Step 9: parameter / matching-strategy ablation for the deep keypoint slot (XFeat).

Why this script exists
----------------------
XFeat is a learned detector + 64-d descriptor.  Two design choices had to be
made before running the full protocol, and both are decided on data:

1. matching rule.  The hand-crafted SIFT slot uses Lowe's ratio test.  Learned
   descriptors are L2-normalised and often have a near-duplicate second
   neighbour inside the same cell, so the ratio test can delete true matches.
   We compare MNN (mutual nearest neighbour), ratio 0.75, ratio 0.85 and
   MNN + ratio 0.90 / 0.95 on a stratified sample of genuine / impostor pairs
   from the FIRE *validation* split (the test split is never touched here).

2. keypoint budget.  The detector returns a score for every cell; the OpenCV
   default scoreThreshold=0.5 keeps only a handful of points on retinal
   images, so we use 0.0 and cap the budget instead.  Budgets 500 / 1000 /
   2000 / 3000 are compared with the same sample pairs.

Outputs
-------
outputs/results/xfeat_matching_ablation.csv
outputs/results/xfeat_param_ablation.csv
outputs/logs/xfeat_ablation.log
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import pandas as pd

from fundus_auth.config import (
    RESULT_DIR,
    XFEAT_INPUT_SIZE,
    XFEAT_MODEL,
    RATIO_TEST,
    WORK_SIZE,
    ensure_output_dirs,
)
from fundus_auth.dataset import load_index
from fundus_auth.features_keypoint import _ransac_inliers, extract_keypoints
from fundus_auth.preprocess import preprocess_record
from fundus_auth.splits import get_partition, load_splits

SEED = 2026


def make_pairs(queries: pd.DataFrame, gallery: pd.DataFrame, n_impostor: int = 200):
    """Return list of (q_idx, g_idx, is_genuine) on the val split."""
    pairs = []
    q_eye = queries["eye_id"].to_numpy()
    g_eye = gallery["eye_id"].to_numpy()
    rng = np.random.default_rng(SEED)
    for i in range(len(queries)):
        same = np.flatnonzero(g_eye == q_eye[i])
        if len(same):
            pairs.append((i, int(same[0]), True))
    impostors = []
    for i in range(len(queries)):
        diff = np.flatnonzero(g_eye != q_eye[i])
        pick = rng.choice(diff, size=min(3, len(diff)), replace=False)
        impostors.extend((i, int(j), False) for j in pick)
    impostors = impostors[:n_impostor]
    return pairs + impostors


def pair_inliers(points_q, desc_q, points_g, desc_g, strategy: str):
    if len(desc_q) < 2 or len(desc_g) < 2:
        return 0, 0
    sim = desc_q @ desc_g.T
    q_best = sim.argmax(axis=1)
    if strategy == "mnn":
        g_best = sim.argmax(axis=0)
        idx = np.flatnonzero(g_best[q_best] == np.arange(len(desc_q)))
        qi, gi = idx, q_best[idx]
    elif strategy.startswith("ratio"):
        ratio = float(strategy.split("_")[1])
        part = np.argpartition(-sim, 1, axis=1)[:, :2]
        rows = np.arange(sim.shape[0])
        s0 = sim[rows, part[:, 0]]
        s1 = sim[rows, part[:, 1]]
        best = np.where(s1 > s0, part[:, 1], part[:, 0])
        sbest = np.maximum(s0, s1)
        ssecond = np.minimum(s0, s1)
        d1 = np.sqrt(np.maximum(2 - 2 * sbest, 0))
        d2 = np.sqrt(np.maximum(2 - 2 * ssecond, 1e-12))
        qi = np.flatnonzero(d1 < ratio * d2)
        gi = best[qi]
    elif strategy.startswith("mnn_ratio_"):
        ratio = float(strategy.rsplit("_", 1)[1])
        g_best = sim.argmax(axis=0)
        idx = np.flatnonzero(g_best[q_best] == np.arange(len(desc_q)))
        part = np.argpartition(-sim, 1, axis=1)[:, :2]
        rows = np.arange(sim.shape[0])
        s0 = sim[rows, part[:, 0]]
        s1 = sim[rows, part[:, 1]]
        sbest = np.maximum(s0, s1)
        ssecond = np.minimum(s0, s1)
        d1 = np.sqrt(np.maximum(2 - 2 * sbest, 0))
        d2 = np.sqrt(np.maximum(2 - 2 * ssecond, 1e-12))
        keep = d1[idx] < ratio * d2[idx]
        qi, gi = idx[keep], q_best[idx[keep]]
    else:
        raise ValueError(strategy)
    if len(qi) < 4:
        return int(len(qi)), 0
    inl = _ransac_inliers(points_q[qi], points_g[gi], np.arange(len(qi)))
    return int(len(qi)), int(inl)


def summarise(rows: pd.DataFrame, key_cols: list[str]) -> pd.DataFrame:
    out = []
    for keys, grp in rows.groupby(key_cols):
        gen = grp[grp.is_genuine]
        imp = grp[~grp.is_genuine]
        rec = dict(zip(key_cols, keys if isinstance(keys, tuple) else (keys,)))
        rec.update({
            "genuine_median": float(gen.inliers.median()),
            "genuine_min": int(gen.inliers.min()),
            "genuine_mean": float(gen.inliers.mean()),
            "impostor_median": float(imp.inliers.median()),
            "impostor_max": int(imp.inliers.max()),
            "impostor_mean": float(imp.inliers.mean()),
            "margin_min_g_max_i": int(gen.inliers.min() - imp.inliers.max()),
            "genuine_median_good": float(gen.good.median()),
            "n_genuine": int(len(gen)),
            "n_impostor": int(len(imp)),
        })
        out.append(rec)
    return pd.DataFrame(out)


def main() -> None:
    ensure_output_dirs()
    splits = load_splits()
    dataset = "fire"
    queries, gallery = get_partition(dataset, "val", splits)
    pairs = make_pairs(queries, gallery)
    print(f"sample pairs: {sum(p[2] for p in pairs)} genuine, {sum(not p[2] for p in pairs)} impostor", flush=True)

    # preprocess every needed image once
    index = load_index(dataset).set_index("image_id")
    needed = sorted({queries.iloc[i]["image_id"] for i, _, _ in pairs}
                    | {gallery.iloc[j]["image_id"] for _, j, _ in pairs})
    records = {}
    for iid in needed:
        row = index.loc[iid]
        records[iid] = preprocess_record(row["path"], dataset, image_id=iid, target=WORK_SIZE)

    # 1) score-threshold behaviour on 5 images
    probe = needed[:5]
    buf = np.fromfile(str(XFEAT_MODEL), dtype=np.uint8)
    thr_rows = []
    for thr in [0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.0]:
        det = cv2.XFeat_createFromMemory(buf, 100000, float(thr), (XFEAT_INPUT_SIZE, XFEAT_INPUT_SIZE))
        counts = []
        for iid in probe:
            kp, _ = det.detectAndCompute(records[iid]["enhanced"], records[iid]["fov_mask"])
            counts.append(len(kp))
        thr_rows.append({"score_threshold": thr, "mean_keypoints": float(np.mean(counts)),
                         "max_keypoints_possible": int(np.max(counts))})
        print(f"scoreThreshold={thr}: mean kp={np.mean(counts):.0f}", flush=True)
    pd.DataFrame(thr_rows).to_csv(RESULT_DIR / "xfeat_score_threshold.csv", index=False, encoding="utf-8-sig")

    # 2) matching strategy + keypoint budget
    budgets = [500, 1000, 2000, 3000]
    strategies = ["mnn", "ratio_0.75", "ratio_0.85", "mnn_ratio_0.90", "mnn_ratio_0.95"]
    rows = []
    for budget in budgets:
        det = cv2.XFeat_createFromMemory(buf, budget, 0.0, (XFEAT_INPUT_SIZE, XFEAT_INPUT_SIZE))
        feats = {}
        for iid in needed:
            rec = records[iid]
            t = time.time()
            kp, desc = det.detectAndCompute(rec["enhanced"], rec["fov_mask"])
            feats[iid] = (np.array([k.pt for k in kp], np.float32), desc.astype(np.float32))
        for strat in strategies:
            started = time.time()
            for i, j, is_gen in pairs:
                iid, gid = queries.iloc[i]["image_id"], gallery.iloc[j]["image_id"]
                pq, dq = feats[iid]
                pg, dg = feats[gid]
                good, inl = pair_inliers(pq, dq, pg, dg, strat)
                rows.append({"budget": budget, "strategy": strat, "query": iid, "gallery": gid,
                             "is_genuine": bool(is_gen), "good": good, "inliers": inl,
                             "kp_q": len(pq), "kp_g": len(pg)})
            print(f"budget={budget} strategy={strat}: {time.time() - started:.1f}s", flush=True)

    raw = pd.DataFrame(rows)
    raw.to_csv(RESULT_DIR / "xfeat_ablation_pairs.csv", index=False, encoding="utf-8-sig")
    summary = summarise(raw, ["budget", "strategy"])
    summary.to_csv(RESULT_DIR / "xfeat_matching_ablation.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False), flush=True)
    # merged budget table at MNN
    mnn = summary[summary.strategy == "mnn"].copy()
    mnn.to_csv(RESULT_DIR / "xfeat_param_ablation.csv", index=False, encoding="utf-8-sig")

    # 3) extraction timing: XFeat vs SIFT (per image, same 768 input)
    sift = cv2.SIFT_create(nfeatures=3000, contrastThreshold=0.02, edgeThreshold=10)
    det = cv2.XFeat_createFromMemory(buf, 3000, 0.0, (XFEAT_INPUT_SIZE, XFEAT_INPUT_SIZE))
    t_x, t_s, n_x, n_s = [], [], [], []
    for iid in probe * 2:
        rec = records[iid]
        t = time.time(); kp, _ = det.detectAndCompute(rec["enhanced"], rec["fov_mask"]); t_x.append(time.time() - t)
        n_x.append(len(kp))
        t = time.time(); kp, _ = sift.detectAndCompute(rec["enhanced"], None); t_s.append(time.time() - t)
        n_s.append(len(kp))
    timing = pd.DataFrame([
        {"method": "xfeat", "extract_sec_mean": float(np.mean(t_x)), "extract_sec_median": float(np.median(t_x)),
         "keypoints_mean": float(np.mean(n_x))},
        {"method": "sift", "extract_sec_mean": float(np.mean(t_s)), "extract_sec_median": float(np.median(t_s)),
         "keypoints_mean": float(np.mean(n_s))},
    ])
    timing.to_csv(RESULT_DIR / "xfeat_timing.csv", index=False, encoding="utf-8-sig")
    print(timing.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
