"""Step 12: anti-overfitting / robustness-of-conclusions checks.

The frozen protocol already prevents the classic leakage (identity-level split,
threshold tuned on validation only and frozen to test).  This script adds
quantitative evidence that the reported conclusions are not an artefact of one
lucky split, one lucky threshold or one lucky hyper-parameter choice:

A  leakage audit        identity disjointness, cross-partition md5 duplicates,
                        threshold recomputed from val == recorded, frozen tau.
B  threshold stability  zero-FPR / accept-all margins around tau on val and
                        test, leave-one-identity-out threshold jackknife,
                        alternative tuning objective (balanced accuracy).
C  repeated splits      20 fresh random identity-level splits (FIRE: eyes,
                        Vistel: staff) of the full score matrices; threshold
                        tuned on the new val half and evaluated on the new test
                        half; mean / std / min / max of test auth accuracy.
                        FIRE also reports the duplicate-free variant.
D  cluster bootstrap    eye-level bootstrap CI of test auth accuracy, compared
                        with the naive query-level bootstrap CI.
E  significance         exact McNemar tests between every pair of methods.
F  hyper-parameter      XFeat matching-rule ablation repeated on Vistel val,
                        the rule itself was selected on FIRE val only.

Outputs
-------
outputs/results/overfit_leakage_audit.csv
outputs/results/overfit_leakage_summary.json
outputs/results/overfit_threshold_stability.csv
outputs/results/overfit_repeated_splits.csv
outputs/results/overfit_repeated_splits_raw.csv
outputs/results/overfit_cluster_bootstrap.csv
outputs/results/overfit_significance.csv
outputs/results/overfit_xfeat_param_transfer.csv
outputs/figures/fig_overfit_guard.png
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from fundus_auth.config import (
    FIGURE_DIR,
    RESULT_DIR,
    SCORE_DIR,
    THRESHOLD_OBJECTIVE,
    ensure_output_dirs,
)
from fundus_auth.dataset import load_index
from fundus_auth.evaluate import bootstrap_ci, make_view, tune_threshold
from fundus_auth.features_deep import get_xfeat_cached
from fundus_auth.features_global import load_global_features
from fundus_auth.splits import get_partition, load_splits

DATASETS = ["fire", "vistel"]
KEYPOINT_METHODS = ["sift", "xfeat", "sift_l2", "orb"]
GLOBAL_DESCRIPTORS = ["hog", "color", "lbp", "gabor"]
LABELS = KEYPOINT_METHODS + GLOBAL_DESCRIPTORS
ORDER = ["sift", "xfeat", "sift_l2", "orb", "hog", "color", "lbp", "gabor"]
LABEL_CN = {
    "sift": "RootSIFT", "xfeat": "XFeat", "sift_l2": "SIFT-L2", "orb": "ORB",
    "hog": "HOG", "color": "颜色", "lbp": "LBP", "gabor": "Gabor",
}
COLORS = {"sift": "#c0392b", "xfeat": "#2c3e50", "sift_l2": "#e67e22", "orb": "#8e44ad",
          "hog": "#2980b9", "color": "#27ae60", "lbp": "#7f8c8d", "gabor": "#16a085"}
N_SPLITS = 20
BOOT_REPS = 2000
BASE_SEED = 20260
TEST_SEED = 2026


# --------------------------------------------------------------------------- helpers
def load_metrics() -> pd.DataFrame:
    return pd.read_csv(RESULT_DIR / "metrics_main.csv", encoding="utf-8-sig")


def frozen_tau(metrics: pd.DataFrame, dataset: str, label: str) -> float:
    row = metrics[
        (metrics["dataset"] == dataset)
        & (metrics["label"] == label)
        & (metrics["partition"] == "val")
    ]
    return float(row["tau"].iloc[0])


def load_partition_scores(dataset: str, label: str, partition: str):
    kp = SCORE_DIR / f"{dataset}__keypoint__{label}__{partition}.npz"
    if kp.exists():
        data = np.load(kp, allow_pickle=True)
        return {k: data[k] for k in data.files}, "inliers"
    gl = SCORE_DIR / f"{dataset}__global__{label}__{partition}.npz"
    data = np.load(gl, allow_pickle=True)
    return {k: data[k] for k in data.files}, "score"


def partition_view(dataset: str, label: str, partition: str):
    data, key = load_partition_scores(dataset, label, partition)
    return make_view(data[key], data["query_eye"], data["gallery_eye"])


def eye_groups(view, dataset: str) -> np.ndarray:
    """Leave-one-out grouping unit: eye for FIRE, staff (both eyes) for Vistel."""
    q_eyes = np.array([view.eyes[i] for i in view.true_idx], dtype=object)
    if dataset == "fire":
        return q_eyes
    return np.array([str(e).split(":", 1)[1].rsplit("_", 1)[0] for e in q_eyes], dtype=object)


def margin_stats(view, tau: float) -> dict:
    min_top1 = float(view.top1_score.min())
    max_imp = float(view.impostor.max())
    return {
        "min_top1": min_top1,
        "max_impostor": max_imp,
        "plateau": min_top1 - max_imp,
        "margin_up": min_top1 - tau,
        "margin_down": tau - max_imp,
        "rank1_all": bool(view.rank1.all()),
    }


# --------------------------------------------------------------------------- A
def part_a_leakage(metrics: pd.DataFrame) -> pd.DataFrame:
    splits = load_splits()
    body = {k: v for k, v in splits.items() if k != "sha256"}
    sha = hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    summary = {"splits_sha256_ok": bool(sha == splits.get("sha256")), "datasets": {}}
    rows = []

    for dataset in DATASETS:
        index = load_index(dataset)
        md5 = dict(zip(index["image_id"], index["md5"]))
        section = splits[dataset]
        val_eyes = set(section["val_eyes"] if dataset == "fire" else section["val_eyes_full"])
        test_eyes = set(section["test_eyes"] if dataset == "fire" else section["test_eyes_full"])
        eye_overlap = len(val_eyes & test_eyes)
        staff_overlap = (
            len(set(section["val_staff"]) & set(section["test_staff"])) if dataset == "vistel" else None
        )
        part_info = {}
        md5_sets = {}
        for partition in ("val", "test"):
            queries, gallery = get_partition(dataset, partition, splits)
            q_md5 = set(queries["image_id"].map(md5))
            g_md5 = set(gallery["image_id"].map(md5))
            part_info[partition] = {
                "queries": int(len(queries)),
                "query_eyes": int(queries["eye_id"].nunique()),
                "gallery": int(len(gallery)),
                "gallery_eyes": int(gallery["eye_id"].nunique()),
                "query_gallery_id_overlap": int(len(set(queries["image_id"]) & set(gallery["image_id"]))),
                "query_gallery_md5_overlap": int(len(q_md5 & g_md5)),
                "queries_with_exact_dup_in_gallery": int(queries["image_id"].map(md5).isin(g_md5).sum()),
            }
            md5_sets[partition] = q_md5 | g_md5
        cross_md5 = len(md5_sets["val"] & md5_sets["test"])
        summary["datasets"][dataset] = {
            "eye_overlap": int(eye_overlap),
            "staff_overlap": staff_overlap,
            "md5_cross_partition": int(cross_md5),
            **{f"{p}_{k}": v for p, d in part_info.items() for k, v in d.items()},
        }

        for label in LABELS:
            vv = partition_view(dataset, label, "val")
            vt = partition_view(dataset, label, "test")
            tau_recorded = frozen_tau(metrics, dataset, label)
            tau_re = float(tune_threshold(vv.genuine, vv.impostor, THRESHOLD_OBJECTIVE)["tau"])
            auth_re = float(vt.at_threshold(tau_recorded)["auth_acc"])
            auth_rec = float(
                metrics[
                    (metrics["dataset"] == dataset)
                    & (metrics["label"] == label)
                    & (metrics["partition"] == "test")
                ]["auth_acc"].iloc[0]
            )
            rows.append({
                "dataset": dataset,
                "label": label,
                "eye_disjoint": bool(eye_overlap == 0),
                "md5_cross_partition": int(cross_md5),
                "md5_dups_val": part_info["val"]["queries_with_exact_dup_in_gallery"],
                "md5_dups_test": part_info["test"]["queries_with_exact_dup_in_gallery"],
                "tau_from_val_recomputed": tau_re,
                "tau_recorded": tau_recorded,
                "tau_match": bool(np.isclose(tau_re, tau_recorded)),
                "test_auth_recomputed": auth_re,
                "test_auth_recorded": auth_rec,
                "test_auth_match": bool(np.isclose(auth_re, auth_rec)),
            })

    df = pd.DataFrame(rows)
    df.to_csv(RESULT_DIR / "overfit_leakage_audit.csv", index=False, encoding="utf-8-sig")
    with open(RESULT_DIR / "overfit_leakage_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(
        f"audit rows={len(df)} tau_match={df.tau_match.all()} "
        f"test_auth_match={df.test_auth_match.all()}"
    )
    return df


# --------------------------------------------------------------------------- B
def part_a2_cross_identity_duplicates(min_inliers: int = 300) -> pd.DataFrame:
    """Find near-duplicate images whose bytes differ (md5) but content matches across eyes."""
    rows = []
    for dataset in DATASETS:
        path = SCORE_DIR / f"{dataset}__keypoint__sift__full.npz"
        if not path.exists():
            continue
        data = np.load(path, allow_pickle=True)
        score = data["inliers"]
        q_eye = [str(x) for x in data["query_eye"]]
        g_eye = [str(x) for x in data["gallery_eye"]]
        q_ids = [str(x) for x in data["query_ids"]]
        g_ids = [str(x) for x in data["gallery_ids"]]
        for i, j in zip(*np.where(score >= min_inliers)):
            if q_eye[i] != g_eye[j]:
                rows.append({
                    "dataset": dataset,
                    "query_id": q_ids[i],
                    "gallery_id": g_ids[j],
                    "query_eye": q_eye[i],
                    "gallery_eye": g_eye[j],
                    "inliers": int(score[i, j]),
                })
    df = pd.DataFrame(rows)
    df.to_csv(RESULT_DIR / "overfit_cross_identity_duplicates.csv", index=False, encoding="utf-8-sig")
    print(f"cross-identity near-duplicate pairs (sift inliers >= {min_inliers}): {len(df)}")
    if len(df):
        print(df.to_string(index=False))
    return df


# --------------------------------------------------------------------------- B
def part_b_threshold(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dataset in DATASETS:
        for label in LABELS:
            tau = frozen_tau(metrics, dataset, label)
            vv = partition_view(dataset, label, "val")
            vt = partition_view(dataset, label, "test")
            vstats = margin_stats(vv, tau)
            tstats = margin_stats(vt, tau)

            groups = eye_groups(vv, dataset)
            units = sorted(set(groups.tolist()))
            jk_taus, jk_auth = [], []
            for unit in units:
                keep = groups != unit
                tau_jk = float(tune_threshold(vv.genuine[keep], vv.impostor[keep], THRESHOLD_OBJECTIVE)["tau"])
                jk_taus.append(tau_jk)
                jk_auth.append(float((vt.rank1 & (vt.top1_score >= tau_jk)).mean()))
            jk_taus = np.asarray(jk_taus, dtype=float)
            jk_auth = np.asarray(jk_auth, dtype=float)

            tau_alt = float(tune_threshold(vv.genuine, vv.impostor, "accuracy")["tau"])
            rows.append({
                "dataset": dataset,
                "label": label,
                "tau_frozen": tau,
                "val_min_top1": vstats["min_top1"],
                "val_max_impostor": vstats["max_impostor"],
                "val_plateau": vstats["plateau"],
                "val_margin_up": vstats["margin_up"],
                "val_margin_down": vstats["margin_down"],
                "test_min_top1": tstats["min_top1"],
                "test_max_impostor": tstats["max_impostor"],
                "test_plateau": tstats["plateau"],
                "test_margin_up": tstats["margin_up"],
                "test_margin_down": tstats["margin_down"],
                "test_rank1_all": tstats["rank1_all"],
                "jk_groups": len(units),
                "jk_tau_min": float(jk_taus.min()),
                "jk_tau_median": float(np.median(jk_taus)),
                "jk_tau_max": float(jk_taus.max()),
                "jk_tau_std": float(jk_taus.std()),
                "jk_test_auth_min": float(jk_auth.min()),
                "jk_test_auth_median": float(np.median(jk_auth)),
                "jk_test_auth_max": float(jk_auth.max()),
                "tau_alt_objective": tau_alt,
                "test_auth_at_alt_tau": float((vt.rank1 & (vt.top1_score >= tau_alt)).mean()),
            })
    df = pd.DataFrame(rows)
    df.to_csv(RESULT_DIR / "overfit_threshold_stability.csv", index=False, encoding="utf-8-sig")
    cols = ["dataset", "label", "tau_frozen", "test_plateau", "test_margin_up", "test_margin_down",
            "jk_tau_min", "jk_tau_max", "jk_test_auth_min"]
    print(df[cols].to_string(index=False))
    return df


# --------------------------------------------------------------------------- C
def load_full_matrices(dataset: str):
    """Full query(role=test) x gallery(role=reference) score matrices, image_id sorted."""
    index = load_index(dataset)
    q = index[index["role"] == "test"].sort_values("image_id").reset_index(drop=True)
    g = index[index["role"] == "reference"].sort_values("image_id").reset_index(drop=True)
    mats = {}
    for method in KEYPOINT_METHODS:
        path = SCORE_DIR / f"{dataset}__keypoint__{method}__full.npz"
        if not path.exists():
            print(f"  [warn] {path.name} missing -> {method} skipped in repeated-split CV")
            continue
        data = np.load(path, allow_pickle=True)
        assert [str(x) for x in data["query_ids"]] == [str(x) for x in q["image_id"]], (dataset, method)
        assert [str(x) for x in data["gallery_ids"]] == [str(x) for x in g["image_id"]], (dataset, method)
        mats[method] = data["inliers"].astype(np.float64)
    image_ids, feats = load_global_features(dataset)
    lookup = {str(x): k for k, x in enumerate(image_ids)}
    qi = np.array([lookup[str(x)] for x in q["image_id"]])
    gi = np.array([lookup[str(x)] for x in g["image_id"]])
    for desc in GLOBAL_DESCRIPTORS:
        a = feats[desc][qi].astype(np.float32)
        b = feats[desc][gi].astype(np.float32)
        a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-9
        b /= np.linalg.norm(b, axis=1, keepdims=True) + 1e-9
        mats[desc] = (a @ b.T).astype(np.float64)
    return q, g, mats


def unit_series(frame: pd.DataFrame, dataset: str) -> np.ndarray:
    if dataset == "fire":
        return frame["eye_id"].astype(str).to_numpy()
    return (
        frame["eye_id"].astype(str).str.split(":", n=1).str[1].str.rsplit("_", n=1).str[0].to_numpy()
    )


def part_c_repeated_splits(n_splits: int = N_SPLITS):
    raw = []
    for dataset in DATASETS:
        q, g, mats = load_full_matrices(dataset)
        q_eye = q["eye_id"].astype(str).to_numpy()
        g_eye = g["eye_id"].astype(str).to_numpy()
        q_unit = unit_series(q, dataset)
        g_unit = unit_series(g, dataset)
        units = sorted(set(q_unit.tolist()) | set(g_unit.tolist()))
        index = load_index(dataset)
        md5 = dict(zip(index["image_id"], index["md5"]))
        q_md5 = q["image_id"].map(md5).to_numpy()
        g_md5 = g["image_id"].map(md5).to_numpy()
        labels = [l for l in LABELS if l in mats]
        print(f"[{dataset}] repeated splits: {len(units)} units, labels={labels}", flush=True)

        for split in range(n_splits):
            seed = BASE_SEED + split
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(units))
            val_units = {units[i] for i in perm[: len(units) // 2]}
            val_q = np.array([u in val_units for u in q_unit])
            val_g = np.array([u in val_units for u in g_unit])
            for label in labels:
                score = mats[label]
                tau = None
                for partition, mq, mg in (("val", val_q, val_g), ("test", ~val_q, ~val_g)):
                    rows_idx = np.flatnonzero(mq)
                    cols_idx = np.flatnonzero(mg)
                    view = make_view(
                        score[np.ix_(rows_idx, cols_idx)], q_eye[rows_idx], g_eye[cols_idx]
                    )
                    if partition == "val":
                        tau = float(
                            tune_threshold(view.genuine, view.impostor, THRESHOLD_OBJECTIVE)["tau"]
                        )
                        continue
                    at = view.at_threshold(tau)
                    correct = view.rank1 & (view.top1_score >= tau)
                    gal_md5 = set(g_md5[cols_idx].tolist())
                    nodup = ~np.isin(q_md5[rows_idx], list(gal_md5))
                    raw.append({
                        "dataset": dataset,
                        "label": label,
                        "split": split,
                        "seed": seed,
                        "n_queries": int(len(view.genuine)),
                        "n_eyes": len(view.eyes),
                        "tau": tau,
                        "rank1": float(at["rank1"]),
                        "auth_acc": float(at["auth_acc"]),
                        "n_nodup": int(nodup.sum()),
                        "rank1_nodup": float(view.rank1[nodup].mean()) if nodup.any() else np.nan,
                        "auth_nodup": float(correct[nodup].mean()) if nodup.any() else np.nan,
                    })
        print(f"[{dataset}] done, raw rows so far {len(raw)}", flush=True)

    raw_df = pd.DataFrame(raw)
    raw_df.to_csv(RESULT_DIR / "overfit_repeated_splits_raw.csv", index=False, encoding="utf-8-sig")

    agg = []
    for (dataset, label), grp in raw_df.groupby(["dataset", "label"]):
        agg.append({
            "dataset": dataset,
            "label": label,
            "n_splits": int(len(grp)),
            "rank1_mean": float(grp.rank1.mean()),
            "rank1_std": float(grp.rank1.std(ddof=1)),
            "rank1_min": float(grp.rank1.min()),
            "auth_mean": float(grp.auth_acc.mean()),
            "auth_std": float(grp.auth_acc.std(ddof=1)),
            "auth_min": float(grp.auth_acc.min()),
            "auth_max": float(grp.auth_acc.max()),
            "n_perfect_splits": int((grp.auth_acc == 1.0).sum()),
            "tau_mean": float(grp.tau.mean()),
            "tau_std": float(grp.tau.std(ddof=1)),
            "tau_min": float(grp.tau.min()),
            "tau_max": float(grp.tau.max()),
            "n_nodup_mean": float(grp.n_nodup.mean()),
            "auth_nodup_mean": float(grp.auth_nodup.mean()),
            "auth_nodup_min": float(grp.auth_nodup.min()),
            "rank1_nodup_mean": float(grp.rank1_nodup.mean()),
        })
    agg_df = pd.DataFrame(agg)
    agg_df["_order"] = agg_df["label"].map({l: i for i, l in enumerate(ORDER)})
    agg_df = agg_df.sort_values(["dataset", "_order"]).drop(columns="_order").reset_index(drop=True)
    agg_df.to_csv(RESULT_DIR / "overfit_repeated_splits.csv", index=False, encoding="utf-8-sig")
    cols = ["dataset", "label", "n_splits", "rank1_mean", "rank1_std", "auth_mean", "auth_std",
            "auth_min", "auth_max", "n_perfect_splits", "tau_mean", "tau_std"]
    print(agg_df[cols].to_string(index=False))
    if len(agg_df):
        print("\nFIRE duplicate-free CV:")
        print(agg_df[agg_df.dataset == "fire"][
            ["label", "n_nodup_mean", "rank1_nodup_mean", "auth_nodup_mean", "auth_nodup_min"]
        ].to_string(index=False))
    return raw_df, agg_df


# --------------------------------------------------------------------------- D
def part_d_cluster_bootstrap(metrics: pd.DataFrame, reps: int = BOOT_REPS) -> pd.DataFrame:
    rows = []
    for dataset in DATASETS:
        for label in LABELS:
            tau = frozen_tau(metrics, dataset, label)
            vt = partition_view(dataset, label, "test")
            correct = (vt.rank1 & (vt.top1_score >= tau)).astype(float)
            q_eyes = np.array([vt.eyes[i] for i in vt.true_idx], dtype=object)
            eyes, inv = np.unique(q_eyes, return_inverse=True)
            eye_sum = np.bincount(inv, weights=correct, minlength=len(eyes))
            eye_cnt = np.bincount(inv, minlength=len(eyes))
            rng = np.random.default_rng(TEST_SEED)
            draws = rng.integers(0, len(eyes), size=(reps, len(eyes)))
            stats_ = eye_sum[draws].sum(axis=1) / eye_cnt[draws].sum(axis=1)
            c_lo, c_hi = np.percentile(stats_, [2.5, 97.5])
            q_lo, q_hi = bootstrap_ci(correct)
            rows.append({
                "dataset": dataset,
                "label": label,
                "n_queries": int(len(correct)),
                "n_eyes": int(len(eyes)),
                "auth_acc": float(correct.mean()),
                "query_boot_lo": q_lo,
                "query_boot_hi": q_hi,
                "eye_boot_lo": float(c_lo),
                "eye_boot_hi": float(c_hi),
                "query_ci_width": float(q_hi - q_lo),
                "eye_ci_width": float(c_hi - c_lo),
            })
    df = pd.DataFrame(rows)
    df.to_csv(RESULT_DIR / "overfit_cluster_bootstrap.csv", index=False, encoding="utf-8-sig")
    print(df[["dataset", "label", "n_queries", "n_eyes", "auth_acc", "query_boot_lo", "query_boot_hi",
              "eye_boot_lo", "eye_boot_hi"]].to_string(index=False))
    return df


# --------------------------------------------------------------------------- E
def part_e_significance(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dataset in DATASETS:
        correct = {}
        for label in LABELS:
            tau = frozen_tau(metrics, dataset, label)
            vt = partition_view(dataset, label, "test")
            correct[label] = vt.rank1 & (vt.top1_score >= tau)
        for i, a in enumerate(LABELS):
            for b in LABELS[i + 1:]:
                ca, cb = correct[a], correct[b]
                a_only = int(np.sum(ca & ~cb))
                b_only = int(np.sum(~ca & cb))
                n = a_only + b_only
                p = float(binomtest(a_only, n, 0.5).pvalue) if n > 0 else 1.0
                rows.append({
                    "dataset": dataset,
                    "method_a": a,
                    "method_b": b,
                    "n_queries": int(len(ca)),
                    "a_only_correct": a_only,
                    "b_only_correct": b_only,
                    "n_discordant": n,
                    "p_value": p,
                    "significant_0_05": bool(p < 0.05),
                })
    df = pd.DataFrame(rows)
    df.to_csv(RESULT_DIR / "overfit_significance.csv", index=False, encoding="utf-8-sig")
    sig = df[df.significant_0_05.groupby(df.dataset).transform("any") & df.significant_0_05]
    print(df[(df.dataset == "fire") & (df.method_a == "sift")].to_string(index=False))
    print(f"pairs={len(df)} significant={int(df.significant_0_05.sum())}")
    return df


# --------------------------------------------------------------------------- F
def sample_val_pairs(queries: pd.DataFrame, gallery: pd.DataFrame, n_impostor: int = 200,
                     seed: int = TEST_SEED):
    rng = np.random.default_rng(seed)
    q_eye = queries["eye_id"].to_numpy()
    g_eye = gallery["eye_id"].to_numpy()
    pairs = []
    for i in range(len(queries)):
        same = np.flatnonzero(g_eye == q_eye[i])
        if len(same):
            pairs.append((i, int(same[0]), True))
    per = max(1, n_impostor // max(len(queries), 1))
    impostor = []
    for i in range(len(queries)):
        diff = np.flatnonzero(g_eye != q_eye[i])
        if diff.size == 0:
            continue
        pick = rng.choice(diff, size=min(per, diff.size), replace=False)
        impostor.extend((i, int(j), False) for j in pick)
    return pairs + impostor[:n_impostor]


def _load_xfeat_ablation_module():
    path = Path(__file__).resolve().parent / "09_xfeat_ablation.py"
    spec = importlib.util.spec_from_file_location("xfeat_ablation_mod", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def part_f_xfeat_transfer() -> pd.DataFrame:
    rows = []
    fire_tbl = pd.read_csv(RESULT_DIR / "xfeat_matching_ablation.csv", encoding="utf-8-sig")
    for _, r in fire_tbl[fire_tbl.budget == 3000].iterrows():
        rows.append({
            "dataset": "fire_val(original)",
            "strategy": r["strategy"],
            "budget": 3000,
            "n_genuine": int(r["n_genuine"]),
            "n_impostor": int(r["n_impostor"]),
            "genuine_min": int(r["genuine_min"]),
            "genuine_median": float(r["genuine_median"]),
            "impostor_max": int(r["impostor_max"]),
            "margin": int(r["margin_min_g_max_i"]),
        })

    module = _load_xfeat_ablation_module()
    splits = load_splits()
    dataset = "vistel"
    queries, gallery = get_partition(dataset, "val", splits)
    pairs = sample_val_pairs(queries, gallery)
    index = load_index(dataset).set_index("image_id", drop=False)
    needed = sorted(
        {queries.iloc[i]["image_id"] for i, _, _ in pairs}
        | {gallery.iloc[j]["image_id"] for _, j, _ in pairs}
    )
    feats = {iid: get_xfeat_cached(dataset, index.loc[iid]) for iid in needed}
    strategies = ["mnn", "ratio_0.75", "ratio_0.85", "mnn_ratio_0.90", "mnn_ratio_0.95"]
    records = []
    for strategy in strategies:
        for i, j, is_genuine in pairs:
            iid, gid = queries.iloc[i]["image_id"], gallery.iloc[j]["image_id"]
            pq, dq = feats[iid]
            pg, dg = feats[gid]
            good, inl = module.pair_inliers(pq, dq, pg, dg, strategy)
            records.append({"strategy": strategy, "is_genuine": bool(is_genuine),
                            "good": good, "inliers": inl})
    vdf = pd.DataFrame(records)
    for strategy, grp in vdf.groupby("strategy"):
        gen = grp[grp.is_genuine]
        imp = grp[~grp.is_genuine]
        rows.append({
            "dataset": "vistel_val",
            "strategy": strategy,
            "budget": 3000,
            "n_genuine": int(len(gen)),
            "n_impostor": int(len(imp)),
            "genuine_min": int(gen.inliers.min()),
            "genuine_median": float(gen.inliers.median()),
            "impostor_max": int(imp.inliers.max()),
            "margin": int(gen.inliers.min() - imp.inliers.max()),
        })
    df = pd.DataFrame(rows)
    df.to_csv(RESULT_DIR / "overfit_xfeat_param_transfer.csv", index=False, encoding="utf-8-sig")
    print(df.to_string(index=False))
    return df


# --------------------------------------------------------------------------- G
def _threshold_rules(vval) -> dict:
    """Candidate threshold-selection rules, all using validation scores only.

    ``youden_eer`` is the frozen rule (max Youden J, tie-break closest to EER).
    ``mid_gap`` / ``gap25`` / ``gap10`` replace the tie-break by a margin rule
    inside the positive score gap (max_val_impostor, min_val_genuine]: midpoint,
    25 % above the zero-FPR bound, 10 % above it.  When the gap is not positive
    (global descriptors overlap), they fall back to ``youden_eer``.
    """
    g, i = vval.genuine, vval.impostor
    rules = {
        "youden_eer": float(tune_threshold(g, i, "youden_j")["tau"]),
        "accuracy": float(tune_threshold(g, i, "accuracy")["tau"]),
    }
    hi, lo = float(g.min()), float(i.max())
    if hi > lo:
        rules["mid_gap"] = lo + 0.50 * (hi - lo)
        rules["gap25"] = lo + 0.25 * (hi - lo)
        rules["gap10"] = lo + 0.10 * (hi - lo)
    else:
        rules["mid_gap"] = rules["youden_eer"]
        rules["gap25"] = rules["youden_eer"]
        rules["gap10"] = rules["youden_eer"]
    return rules


def part_g_threshold_rules(n_splits: int = N_SPLITS) -> pd.DataFrame:
    """Compare threshold rules across the same 20 random splits (validation fold selects tau)."""
    raw = []
    for dataset in DATASETS:
        q, g, mats = load_full_matrices(dataset)
        q_eye = q["eye_id"].astype(str).to_numpy()
        g_eye = g["eye_id"].astype(str).to_numpy()
        q_unit = unit_series(q, dataset)
        g_unit = unit_series(g, dataset)
        units = sorted(set(q_unit.tolist()) | set(g_unit.tolist()))
        labels = [l for l in LABELS if l in mats]
        for split in range(n_splits):
            seed = BASE_SEED + split
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(units))
            val_units = {units[i] for i in perm[: len(units) // 2]}
            val_q = np.array([u in val_units for u in q_unit])
            val_g = np.array([u in val_units for u in g_unit])
            rv, cv = np.flatnonzero(val_q), np.flatnonzero(val_g)
            rt, ct = np.flatnonzero(~val_q), np.flatnonzero(~val_g)
            for label in labels:
                score = mats[label]
                vv = make_view(score[np.ix_(rv, cv)], q_eye[rv], g_eye[cv])
                vt = make_view(score[np.ix_(rt, ct)], q_eye[rt], g_eye[ct])
                for rule, tau in _threshold_rules(vv).items():
                    at = vt.at_threshold(tau)
                    raw.append({
                        "dataset": dataset, "label": label, "split": split, "seed": seed,
                        "rule": rule, "tau": float(tau), "auth_acc": float(at["auth_acc"]),
                        "fpr": float(at["fpr"]), "frr": float(at["frr"]), "rank1": float(at["rank1"]),
                    })
    raw_df = pd.DataFrame(raw)
    raw_df.to_csv(RESULT_DIR / "overfit_threshold_rules_raw.csv", index=False, encoding="utf-8-sig")
    agg = []
    for (dataset, label, rule), grp in raw_df.groupby(["dataset", "label", "rule"]):
        agg.append({
            "dataset": dataset, "label": label, "rule": rule, "n_splits": int(len(grp)),
            "auth_mean": float(grp.auth_acc.mean()), "auth_std": float(grp.auth_acc.std(ddof=1)),
            "auth_min": float(grp.auth_acc.min()), "auth_max": float(grp.auth_acc.max()),
            "n_perfect_splits": int((grp.auth_acc == 1.0).sum()),
            "fpr_mean": float(grp.fpr.mean()), "fpr_max": float(grp.fpr.max()),
            "frr_mean": float(grp.frr.mean()), "tau_mean": float(grp.tau.mean()),
        })
    agg_df = pd.DataFrame(agg)
    agg_df["_o1"] = agg_df["label"].map({l: i for i, l in enumerate(ORDER)})
    agg_df["_o2"] = agg_df["rule"].map({r: i for i, r in enumerate(
        ["youden_eer", "mid_gap", "gap25", "gap10", "accuracy"])})
    agg_df = agg_df.sort_values(["dataset", "_o1", "_o2"]).drop(columns=["_o1", "_o2"]).reset_index(drop=True)
    agg_df.to_csv(RESULT_DIR / "overfit_threshold_rules.csv", index=False, encoding="utf-8-sig")
    for dataset in DATASETS:
        print(f"--- {dataset} ---")
        sub = agg_df[agg_df.dataset == dataset]
        print(sub[["label", "rule", "auth_mean", "auth_min", "auth_std", "fpr_mean", "fpr_max",
                   "n_perfect_splits", "tau_mean"]].round(4).to_string(index=False))
    return agg_df


# --------------------------------------------------------------------------- figure
def fig_overfit_guard(agg_df: pd.DataFrame, metrics: pd.DataFrame) -> None:
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.3))
    for ax, dataset in zip(axes, DATASETS):
        sub = agg_df[agg_df.dataset == dataset].set_index("label").reindex(ORDER)
        x = np.arange(len(ORDER))
        means = sub["auth_mean"].to_numpy()
        mins = sub["auth_min"].to_numpy()
        maxs = sub["auth_max"].to_numpy()
        yerr = np.vstack([means - mins, maxs - means])
        ax.bar(x, means, width=0.62, color=[COLORS[l] for l in ORDER], alpha=0.88,
               yerr=yerr, capsize=4, error_kw=dict(lw=1.0, ecolor="#4A5568"))
        frozen = []
        for label in ORDER:
            row = metrics[(metrics.dataset == dataset) & (metrics.label == label)
                          & (metrics.partition == "test")]
            frozen.append(float(row["auth_acc"].iloc[0]))
        ax.plot(x, frozen, "D", color="#111111", ms=5, ls="none", label="冻结划分测试值")
        for xi, mean_v, max_v in zip(x, means, maxs):
            ax.text(xi, max_v + 0.025, f"{mean_v:.2f}", ha="center", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels([LABEL_CN[l] for l in ORDER], fontsize=8.5)
        ax.set_ylim(0, 1.18)
        ax.set_ylabel("测试集认证准确率")
        ax.grid(alpha=0.3, axis="y")
        ax.set_axisbelow(True)
        name = "FIRE" if dataset == "fire" else "Vistel"
        ax.set_title(f"{name}：{N_SPLITS} 次随机身份级重新划分（柱为均值，须线为最小-最大）", fontsize=9.5)
        ax.legend(fontsize=7.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fig_overfit_guard.png")
    plt.close(fig)


def fig_overfit_guard_slide(agg_df: pd.DataFrame, metrics: pd.DataFrame) -> None:
    """Portrait two-panel version for the slide column (stacked FIRE / Vistel)."""
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 200
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 5.9))
    for ax, dataset in zip(axes, DATASETS):
        sub = agg_df[agg_df.dataset == dataset].set_index("label").reindex(ORDER)
        x = np.arange(len(ORDER))
        means = sub["auth_mean"].to_numpy()
        mins = sub["auth_min"].to_numpy()
        maxs = sub["auth_max"].to_numpy()
        yerr = np.vstack([means - mins, maxs - means])
        ax.bar(x, means, width=0.62, color=[COLORS[l] for l in ORDER], alpha=0.88,
               yerr=yerr, capsize=3, error_kw=dict(lw=0.9, ecolor="#4A5568"))
        frozen = []
        for label in ORDER:
            row = metrics[(metrics.dataset == dataset) & (metrics.label == label)
                          & (metrics.partition == "test")]
            frozen.append(float(row["auth_acc"].iloc[0]))
        ax.plot(x, frozen, "D", color="#111111", ms=3.8, ls="none", label="冻结划分测试值")
        for xi, mean_v, max_v in zip(x, means, maxs):
            ax.text(xi, min(max_v + 0.035, 1.15), f"{mean_v:.2f}", ha="center", fontsize=6.3)
        ax.set_xticks(x)
        ax.set_xticklabels([LABEL_CN[l] for l in ORDER], fontsize=7.5)
        ax.set_ylim(0, 1.22)
        ax.set_ylabel("认证准确率", fontsize=8)
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(alpha=0.3, axis="y")
        ax.set_axisbelow(True)
        name = "FIRE" if dataset == "fire" else "Vistel"
        ax.set_title(f"{name}：{N_SPLITS} 次随机身份级重划分（均值 / 最小-最大）", fontsize=8.6)
        ax.legend(fontsize=6.4, loc="lower left")
    fig.tight_layout(pad=0.6)
    fig.savefig(FIGURE_DIR / "fig_overfit_guard_slide.png")
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-xfeat", action="store_true", help="skip the Vistel XFeat ablation (part F)")
    args = parser.parse_args()
    ensure_output_dirs()
    metrics = load_metrics()

    print("=== A leakage audit ===", flush=True)
    part_a_leakage(metrics)
    part_a2_cross_identity_duplicates()
    print("=== B threshold stability ===", flush=True)
    part_b_threshold(metrics)
    print("=== C repeated random splits ===", flush=True)
    _, agg_df = part_c_repeated_splits()
    print("=== D cluster bootstrap ===", flush=True)
    part_d_cluster_bootstrap(metrics)
    print("=== E McNemar significance ===", flush=True)
    part_e_significance(metrics)
    if not args.skip_xfeat:
        print("=== F XFeat hyper-parameter transfer ===", flush=True)
        part_f_xfeat_transfer()
    print("=== G threshold rules (repeated splits) ===", flush=True)
    part_g_threshold_rules()
    print("=== figure ===", flush=True)
    fig_overfit_guard(agg_df, metrics)
    fig_overfit_guard_slide(agg_df, metrics)
    print("done", flush=True)


if __name__ == "__main__":
    main()
