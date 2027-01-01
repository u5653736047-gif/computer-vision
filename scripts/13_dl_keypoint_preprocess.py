"""Step 13: deep keypoint slot on the team's shared preprocessing pipeline.

Why this script exists
----------------------
The team's ``preprocess/`` branch defines one deterministic preprocessing for
the whole project: FOV mask -> crop to the FOV bbox + margin -> resize ->
zero outside FOV -> CLAHE on the green channel, with two products:

* ``traditional/keypoint`` : green + CLAHE, long side 1024 (traditional slot);
* ``dl/cache/size640``     : square 640 cache with RGB, green_clahe, FOV mask
  and train-only statistics (deep slot, 640 = XFeat's native input size).

This step runs the deep keypoint algorithm (XFeat) on those products and puts
it next to the in-house baseline (768x768 square resize, threshold FOV mask)
and the traditional keypoint slot (RootSIFT) on the *same* team inputs, so
that the effect of the preprocessing and the effect of the model are separated.

Protocol is unchanged: frozen identity-level val/test split, Youden-J threshold
tuned on validation only, test evaluated at the frozen tau, score = RANSAC
similarity inliers.  No parameter is chosen on the test split.

Outputs
-------
outputs/scores/{dataset}__team__{variant}__{method}__{val|test}.npz
outputs/results/dl_preprocess_ablation.csv       all rows (val + test)
outputs/results/dl_preprocess_comparison_test.csv test partition, all methods
outputs/results/dl_preprocess_inputs.json        provenance + team stats
outputs/logs/dl_preprocess.log
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from fundus_auth.config import DATA_ROOT, REPO_ROOT, RESULT_DIR, THRESHOLD_OBJECTIVE, ensure_output_dirs
from fundus_auth.evaluate import (
    bootstrap_ci,
    make_view,
    tune_threshold,
    verification_metrics,
    wilson_interval,
)
from fundus_auth.features_dl_team import (
    compute_pairwise_scores_team,
    ensure_team_features,
    load_team_scores,
    save_team_scores,
    team_feature_path,
    team_score_path,
)
from fundus_auth.preprocess_team import TEAM_VARIANTS, dl_stats, team_input_summary
from fundus_auth.splits import get_partition, load_splits

DATASETS = ["fire", "vistel"]
PARTITIONS = ["val", "test"]
DL_CACHE_SIZE = 640
KEYPOINT_LONG_SIDE = 1024

# (method, variants) — XFeat on all three team inputs, RootSIFT on the two
# green-based inputs for a same-input traditional reference.
METHOD_PLAN = [
    ("xfeat", ["team_kp1024", "team_dl640_green", "team_dl640_rgb"]),
    ("sift", ["team_kp1024", "team_dl640_green"]),
]
BASELINE_METHODS = ["sift", "sift_l2", "orb", "xfeat", "hog", "color", "lbp", "gabor"]


def evaluate_matrix(
    score: np.ndarray,
    query_eye: np.ndarray,
    gallery_eye: np.ndarray,
    tau: float | None = None,
) -> tuple[dict, object]:
    """Same metric definition as scripts/04_evaluate.py (kept in sync)."""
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


def run_team_preprocessing(image_size: int = DL_CACHE_SIZE, long_side: int = KEYPOINT_LONG_SIDE) -> None:
    """Call the team's preprocessing scripts with the real dataset root."""
    steps = [
        ["preprocess/common/manifest.py", "--dataset-root", str(DATA_ROOT)],
        ["preprocess/common/audit.py", "--dataset-root", str(DATA_ROOT)],
        ["preprocess/traditional/01_prepare_keypoint.py", "--dataset-root", str(DATA_ROOT),
         "--long-side", str(long_side)],
        ["preprocess/dl/01_build_cache.py", "--dataset-root", str(DATA_ROOT),
         "--image-size", str(image_size)],
        ["preprocess/dl/02_compute_stats.py", "--dataset-root", str(DATA_ROOT),
         "--image-size", str(image_size)],
    ]
    for step in steps:
        cmd = [sys.executable, *step]
        print(f"[prepare] {' '.join(step)}", flush=True)
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, encoding="utf-8")
        tail = "\n".join((proc.stdout or "").strip().splitlines()[-4:])
        if tail:
            print(tail, flush=True)
        if proc.returncode != 0:
            print((proc.stderr or "").strip()[-1500:], flush=True)
            raise RuntimeError(f"team preprocessing step failed ({proc.returncode}): {step[0]}")


def build_scores(dataset: str, jobs: int, force: bool) -> None:
    for method, variants in METHOD_PLAN:
        for variant in variants:
            for partition in PARTITIONS:
                target = team_score_path(dataset, variant, method, partition)
                if target.exists() and not force:
                    print(f"skip existing {target.name}", flush=True)
                    continue
                queries, gallery = get_partition(dataset, partition)
                payload = compute_pairwise_scores_team(
                    dataset, variant, method, queries, gallery, jobs=jobs
                )
                save_team_scores(dataset, variant, method, partition, payload)
                print(f"saved {target.name}", flush=True)


def keypoint_stats(dataset: str, variant: str, method: str, partition: str) -> dict:
    """Mean keypoint count per image for one variant (from cached features)."""
    queries, gallery = get_partition(dataset, partition)
    counts_q, counts_g = [], []
    for frame, bucket in ((queries, counts_q), (gallery, counts_g)):
        for image_id in frame["image_id"]:
            path = team_feature_path(variant, dataset, image_id, method)
            if path.exists():
                with np.load(path) as data:
                    bucket.append(int(len(data["points"])))
    all_counts = counts_q + counts_g
    return {
        "kp_mean": float(np.mean(all_counts)) if all_counts else float("nan"),
        "kp_min": int(np.min(all_counts)) if all_counts else 0,
        "kp_max": int(np.max(all_counts)) if all_counts else 0,
    }


def collect_results() -> pd.DataFrame:
    rows = []
    for dataset in DATASETS:
        for method, variants in METHOD_PLAN:
            for variant in variants:
                if not all(team_score_path(dataset, variant, method, p).exists() for p in PARTITIONS):
                    continue
                val = load_team_scores(dataset, variant, method, "val")
                test = load_team_scores(dataset, variant, method, "test")
                eval_val, _ = evaluate_matrix(val["inliers"], val["query_eye"], val["gallery_eye"])
                eval_test, _ = evaluate_matrix(
                    test["inliers"], test["query_eye"], test["gallery_eye"], tau=eval_val["tau"]
                )
                for partition, ev in (("val", eval_val), ("test", eval_test)):
                    row = {
                        "dataset": dataset,
                        "group": "deep_team" if method == "xfeat" else "traditional_team",
                        "algorithm": method,
                        "input": variant,
                        "input_label": TEAM_VARIANTS[variant]["label"],
                        "label": f"{method}@{variant}",
                        "partition": partition,
                    }
                    row.update(ev)
                    row.update(keypoint_stats(dataset, variant, method, partition))
                    rows.append(row)
    return pd.DataFrame(rows)


def baseline_rows() -> pd.DataFrame:
    path = RESULT_DIR / "metrics_main.csv"
    if not path.exists():
        return pd.DataFrame()
    main = pd.read_csv(path)
    main = main[main["label"].isin(BASELINE_METHODS)].copy()
    main["group"] = np.where(main["slot"] == "global", "global_baseline", "keypoint_baseline")
    main["algorithm"] = main["label"]
    main["input"] = "inhouse768"
    main["input_label"] = np.where(
        main["slot"] == "global", "自研预处理 512/768 全局输入", "自研预处理 768 绿通道 CLAHE"
    )
    main["label"] = main["algorithm"] + "@inhouse768"
    keep = [
        "dataset", "group", "algorithm", "input", "input_label", "label", "partition",
        "tau", "n_queries", "n_eyes", "rank1", "top5", "auc", "eer", "auth_acc", "tpr", "fpr", "frr",
        "accepted_rate", "correct_accepts", "false_rejects", "misidentifications", "rejected_errors",
        "auth_ci_lo", "auth_ci_hi", "boot_lo", "boot_hi", "genuine_mean", "impostor_mean",
    ]
    return main[[c for c in keep if c in main.columns]]


def make_figure(combined: pd.DataFrame, out_name: str = "fig_dl_preprocess.png") -> None:
    """Grouped bars: test auth accuracy of XFeat / RootSIFT across input pipelines."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    from fundus_auth.config import FIGURE_DIR

    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    bars = [
        ("xfeat@team_kp1024", "XFeat\n团队1024", "#1f4e9c"),
        ("xfeat@team_dl640_green", "XFeat\nDL640绿", "#3d7bd6"),
        ("xfeat@team_dl640_rgb", "XFeat\nDL640彩", "#7fb0ea"),
        ("xfeat@inhouse768", "XFeat\n自研768", "#9aa5b1"),
        ("sift@team_kp1024", "RootSIFT\n团队1024", "#9c2f1f"),
        ("sift@team_dl640_green", "RootSIFT\nDL640绿", "#d97b4f"),
        ("sift@inhouse768", "RootSIFT\n自研768", "#b8b2ac"),
        ("hog@inhouse768", "HOG\n自研", "#4f9d8a"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0), sharey=True)
    for ax, dataset in zip(axes, ["fire", "vistel"]):
        part = combined[(combined["dataset"] == dataset) & (combined["partition"] == "test")]
        lookup = part.set_index("label")["auth_acc"].to_dict()
        labels, values, colors = [], [], []
        for label, text, color in bars:
            if label not in lookup:
                continue
            labels.append(text)
            values.append(float(lookup[label]) * 100.0)
            colors.append(color)
        x = np.arange(len(labels))
        ax.bar(x, values, color=colors, width=0.68, edgecolor="white")
        for xi, v in zip(x, values):
            ax.text(xi, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylim(0, 112)
        ax.axhline(100, color="#888888", lw=0.8, ls="--")
        ax.set_title(f"{'FIRE' if dataset == 'fire' else 'Vistel'} 测试集认证准确率（%）", fontsize=12)
        ax.grid(axis="y", alpha=0.3)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    fig.tight_layout()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / out_name, dpi=150)
    plt.close(fig)
    print(f"saved {FIGURE_DIR / out_name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true", help="run the team's preprocessing scripts first")
    parser.add_argument("--dataset", nargs="+", default=DATASETS, choices=DATASETS)
    parser.add_argument("--jobs", type=int, default=4, help="parallel scoring workers (1 = serial)")
    parser.add_argument("--force", action="store_true", help="recompute existing score matrices")
    parser.add_argument("--skip-scores", action="store_true", help="only re-collect results")
    args = parser.parse_args()

    ensure_output_dirs()
    load_splits()
    started = time.time()

    if args.prepare:
        run_team_preprocessing()
    if not args.skip_scores:
        for dataset in args.dataset:
            build_scores(dataset, args.jobs, args.force)

    provenance = team_input_summary()
    for size in (DL_CACHE_SIZE,):
        try:
            provenance["dl_stats"] = dl_stats(size)
        except FileNotFoundError as exc:
            provenance["dl_stats_error"] = str(exc)
    provenance["keypoint_long_side"] = KEYPOINT_LONG_SIDE
    provenance["dl_cache_size"] = DL_CACHE_SIZE
    provenance["method_plan"] = {m: v for m, v in METHOD_PLAN}
    with open(RESULT_DIR / "dl_preprocess_inputs.json", "w", encoding="utf-8") as handle:
        json.dump(provenance, handle, ensure_ascii=False, indent=1)

    new = collect_results()
    if new.empty:
        raise SystemExit("no team score matrices found; run without --skip-scores first")
    new.to_csv(RESULT_DIR / "dl_preprocess_ablation.csv", index=False, encoding="utf-8-sig")

    base = baseline_rows()
    combined = pd.concat([new, base], ignore_index=True, sort=False)
    combined.to_csv(RESULT_DIR / "dl_preprocess_all.csv", index=False, encoding="utf-8-sig")

    test = combined[combined["partition"] == "test"].copy()
    cols = [
        "dataset", "group", "algorithm", "input", "label", "tau", "rank1", "top5", "auc", "eer",
        "auth_acc", "fpr", "frr", "auth_ci_lo", "auth_ci_hi", "kp_mean",
    ]
    table = test[[c for c in cols if c in test.columns]].sort_values(
        ["dataset", "group", "auth_acc"], ascending=[True, True, False]
    )
    table.to_csv(RESULT_DIR / "dl_preprocess_comparison_test.csv", index=False, encoding="utf-8-sig")

    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print("\n=== test partition: deep keypoint on team preprocessing vs baselines ===")
        print(table.to_string(index=False))
    make_figure(combined)
    print(f"\ntotal elapsed {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
