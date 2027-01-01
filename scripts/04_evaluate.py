"""Step 4: unified evaluation, threshold tuning and score-level fusion.

Protocol
--------
Every algorithm produces a query x gallery pair score matrix on the same frozen
val / test partitions.  Pair scores are collapsed to query x eye scores by
taking the maximum over the gallery images of each eye (1:N closed-set).
Verification trials use the genuine score and the best impostor eye score.

Threshold tau is tuned on the *validation* split only (max Youden J) and then
frozen and applied to the *test* split.  Auth accuracy = accepted AND correctly
identified.

Late fusion of keypoint + global scores standardises each pairwise matrix with
statistics from the validation split only, fuses them with weight w, selects w
on validation and reports the frozen test result.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from fundus_auth.config import (
    RESULT_DIR,
    SCORE_DIR,
    THRESHOLD_OBJECTIVE,
    ensure_output_dirs,
)
from fundus_auth.evaluate import (
    bootstrap_ci,
    make_view,
    tune_threshold,
    verification_metrics,
    wilson_interval,
)
from fundus_auth.splits import load_splits

KEYPOINT_METHODS = ["sift", "sift_l2", "orb", "xfeat"]
GLOBAL_DESCRIPTORS = ["hog", "color", "lbp", "gabor"]
DATASETS = ["fire", "vistel"]
PARTITIONS = ["val", "test"]


def kp_path(dataset: str, method: str, partition: str) -> Path:
    return SCORE_DIR / f"{dataset}__keypoint__{method}__{partition}.npz"


def gl_path(dataset: str, descriptor: str, partition: str) -> Path:
    return SCORE_DIR / f"{dataset}__global__{descriptor}__{partition}.npz"


def load_kp(dataset: str, method: str, partition: str) -> dict:
    data = np.load(kp_path(dataset, method, partition), allow_pickle=True)
    return {k: data[k] for k in data.files}


def load_gl(dataset: str, descriptor: str, partition: str) -> dict:
    data = np.load(gl_path(dataset, descriptor, partition), allow_pickle=True)
    return {k: data[k] for k in data.files}


def evaluate_matrix(
    score: np.ndarray,
    query_eye: np.ndarray,
    gallery_eye: np.ndarray,
    tau: float | None = None,
) -> tuple[dict, object]:
    view = make_view(score, query_eye, gallery_eye)
    ver = verification_metrics(view)
    if tau is None:
        tuned = tune_threshold(view.genuine, view.impostor, THRESHOLD_OBJECTIVE)
        tau = tuned["tau"]
    at = view.at_threshold(tau)
    n = len(view.genuine)
    correct = (view.rank1 & (view.top1_score >= tau)).astype(float)
    lo, hi = wilson_interval(int(correct.sum()), n)
    b_lo, b_hi = bootstrap_ci(correct)
    out = {
        "tau": float(tau),
        "n_queries": n,
        "n_eyes": len(view.eyes),
        "rank1": at["rank1"],
        "top5": float(
            (np.argsort(-view.identity, axis=1)[:, :5] == view.true_idx[:, None]).any(axis=1).mean()
        ),
        "auc": ver["auc"],
        "eer": ver["eer"],
        "eer_threshold": ver["eer_threshold"],
        "auth_acc": at["auth_acc"],
        "tpr": at["tpr"],
        "fpr": at["fpr"],
        "frr": at["frr"],
        "accepted_rate": at["accepted_rate"],
        "correct_accepts": at["correct_accepts"],
        "false_rejects": at["false_rejects"],
        "misidentifications": at["misidentifications"],
        "rejected_errors": at["rejected_errors"],
        "auth_ci_lo": lo,
        "auth_ci_hi": hi,
        "boot_lo": b_lo,
        "boot_hi": b_hi,
        "genuine_mean": float(view.genuine.mean()),
        "impostor_mean": float(view.impostor.mean()),
    }
    return out, view


def threshold_curve(view) -> pd.DataFrame:
    """Full validation threshold sweep for reporting the tuning process."""
    scores = np.unique(np.concatenate([view.genuine, view.impostor]))
    rows = []
    for tau in scores:
        tpr = float((view.genuine >= tau).mean())
        fpr = float((view.impostor >= tau).mean())
        rows.append({"tau": float(tau), "tpr": tpr, "fpr": fpr, "j": tpr - fpr})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fusion", action="store_true", help="also run late fusion selection")
    args = parser.parse_args()
    ensure_output_dirs()
    load_splits()

    rows = []
    curve_rows = []
    saved_views = {}

    for dataset in DATASETS:
        methods = []
        for m in KEYPOINT_METHODS:
            if all(kp_path(dataset, m, p).exists() for p in PARTITIONS):
                methods.append(("keypoint", m, "inliers", load_kp))
                methods.append(("keypoint", m, "good", load_kp))
        for d in GLOBAL_DESCRIPTORS:
            if all(gl_path(dataset, d, p).exists() for p in PARTITIONS):
                methods.append(("global", d, "cosine", load_gl))

        for slot, method, score_type, loader in methods:
            val = loader(dataset, method, "val")
            test = loader(dataset, method, "test")
            key = "score" if slot == "global" else score_type
            eval_val, view_val = evaluate_matrix(val[key], val["query_eye"], val["gallery_eye"])
            eval_test, view_test = evaluate_matrix(
                test[key], test["query_eye"], test["gallery_eye"], tau=eval_val["tau"]
            )
            label = method if score_type in ("inliers", "cosine") else f"{method}_{score_type}"
            for partition, ev in (("val", eval_val), ("test", eval_test)):
                row = {"dataset": dataset, "slot": slot, "method": method, "score_type": score_type,
                       "label": label, "partition": partition}
                row.update(ev)
                rows.append(row)
            curve = threshold_curve(view_val)
            curve["dataset"] = dataset
            curve["label"] = label
            curve["slot"] = slot
            curve_rows.append(curve)
            if score_type in ("inliers", "cosine"):
                saved_views[(dataset, label, "val")] = view_val
                saved_views[(dataset, label, "test")] = view_test

    metrics = pd.DataFrame(rows)
    metrics.to_csv(RESULT_DIR / "metrics_all.csv", index=False, encoding="utf-8-sig")
    curves = pd.concat(curve_rows, ignore_index=True)
    curves.to_csv(RESULT_DIR / "threshold_curves_val.csv", index=False, encoding="utf-8-sig")

    # Main table: primary score type per method, test partition (val metrics kept in file).
    main = metrics[
        ((metrics["slot"] == "keypoint") & (metrics["score_type"] == "inliers"))
        | ((metrics["slot"] == "global") & (metrics["score_type"] == "cosine"))
    ].copy()
    main.to_csv(RESULT_DIR / "metrics_main.csv", index=False, encoding="utf-8-sig")
    print(main[["dataset", "label", "partition", "rank1", "top5", "auc", "eer", "tau", "auth_acc"]].to_string(index=False))

    if args.fusion:
        fusion_metrics, fusion_sel = run_fusion(saved_views)
        fusion_metrics.to_csv(RESULT_DIR / "metrics_fusion.csv", index=False, encoding="utf-8-sig")
        fusion_sel.to_csv(RESULT_DIR / "fusion_selection.csv", index=False, encoding="utf-8-sig")
        print("\n=== fusion (test) ===")
        print(fusion_metrics[fusion_metrics.partition == "test"][
            ["dataset", "label", "rank1", "auc", "eer", "tau", "auth_acc"]
        ].to_string(index=False))

    # Concise summary for report text.
    summary = {
        "n_runs": int(len(main)),
        "objective": THRESHOLD_OBJECTIVE,
    }
    with open(RESULT_DIR / "evaluation_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=1)


def _standardise(val: np.ndarray, test: np.ndarray):
    mu = float(val.mean())
    sd = float(val.std() + 1e-9)
    return (val - mu) / sd, (test - mu) / sd, mu, sd


def run_fusion(saved_views: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score-level late fusion on validation; select weight per dataset."""
    sel_rows = []
    out_rows = []
    for dataset in DATASETS:
        kp_labels = [m for m in KEYPOINT_METHODS if (dataset, m, "val") in saved_views]
        gl_labels = [d for d in GLOBAL_DESCRIPTORS if (dataset, d, "val") in saved_views]
        if not kp_labels or not gl_labels:
            continue
        kp_choice = "sift" if "sift" in kp_labels else kp_labels[0]
        # choose the global descriptor with the best validation AUC
        from sklearn.metrics import roc_auc_score

        best_gl, best_auc = None, -1.0
        for g in gl_labels:
            v = saved_views[(dataset, g, "val")]
            labels = np.r_[np.ones(len(v.genuine)), np.zeros(len(v.impostor))]
            auc = roc_auc_score(labels, np.r_[v.genuine, v.impostor])
            if auc > best_auc:
                best_gl, best_auc = g, auc

        # Rebuild pairwise matrices from source score files for standardisation.
        for kp_label, gl_label in [(kp_choice, best_gl)]:
            kp_val = load_kp(dataset, kp_label, "val"); kp_test = load_kp(dataset, kp_label, "test")
            gl_val = load_gl(dataset, gl_label, "val"); gl_test = load_gl(dataset, gl_label, "test")
            kv, kt, kmu, ksd = _standardise(kp_val["inliers"].astype(float), kp_test["inliers"].astype(float))
            gv, gt, gmu, gsd = _standardise(gl_val["score"].astype(float), gl_test["score"].astype(float))
            best = None
            for w in np.round(np.arange(0.0, 1.01, 0.1), 2):
                fv = w * kv + (1 - w) * gv
                ev, _ = evaluate_matrix(fv, kp_val["query_eye"], kp_val["gallery_eye"])
                ev["weight_kp"] = float(w)
                ev["weight_gl"] = float(1 - w)
                sel_rows.append({"dataset": dataset, "kp": kp_label, "gl": gl_label, **ev})
                score_key = (ev["auth_acc"], ev["auc"], ev["rank1"])
                if best is None or score_key > best[0]:
                    best = (score_key, float(w), ev)
            _, w_best, ev_val = best
            ft = w_best * kt + (1 - w_best) * gt
            ev_test, _ = evaluate_matrix(ft, kp_test["query_eye"], kp_test["gallery_eye"], tau=ev_val["tau"])
            for partition, ev in (("val", ev_val), ("test", ev_test)):
                row = {"dataset": dataset, "slot": "fusion", "method": f"{kp_label}+{gl_label}",
                       "score_type": "late_fusion", "label": f"fusion_{kp_label}_{gl_label}",
                       "partition": partition, "weight_kp": w_best, "weight_gl": 1 - w_best,
                       "kp_mu": kmu, "kp_sd": ksd, "gl_mu": gmu, "gl_sd": gsd}
                row.update(ev)
                out_rows.append(row)
    return pd.DataFrame(out_rows), pd.DataFrame(sel_rows)


if __name__ == "__main__":
    main()
